"""
make_synth_mispron.py — 합성 오발음 데이터 생성 (B2 학습용 · T2 시험용 매니페스트)
==================================================================================
계획서 docs/model-v2-plan.md §3.2. 절차·정의 전문은 docs/model-v2-synth.md.

  1. 텍스트 단계 (mispron_synth.build_text_plan)
     문장(loanword_corpus) → 기대 발음 = G2P → 자모 교란 + 기록 → G2P 를 다시 적용해도 그대로인 글자열만
  2. 합성: 학습용(B2)은 --train_engines, 시험용(T2)은 --eval_engines.
     학습용에 gtts·mms·xtts 를 주면 멈춘다(docs/datasets-and-licenses.md). 두 목록이 겹쳐도 멈춘다.
  3. 충실도 필터: 독립 인식기(eval_v2 의 slplab CTC 자모 모델)의 출력과 의도한 글자열의 자모 일치도가
     기준 미만이거나, 인식기가 교란 자리를 기대 발음으로 들었으면 버린다. 버린 비율은 유형별로 summary.md 에.
  4. 분리 규칙 확인(mispron_synth.check_split) → 매니페스트(라벨 규약 v2), 확인용 표본 폴더, 요약

산출물 (기본 data_v2/synth_mispron/<run_name>/ — gitignore, 커밋하지 않는다)
  B2/train.jsonl, B2/validation.jsonl   학습용. label_type=synthetic_asheard. --apply_g2p 로 읽으면 라벨이 지워진다
  T2.jsonl, T2.meta.json                시험용. --install_t2 면 data_v2/testsets/T2.* 로도 복사(eval_v2 가 읽는 곳)
  t2_audit/                             T2 라벨 노이즈 표본 청취 시트(--t2_audit_n 개). 채운 뒤 t2_audit.py apply
  wavs/{train,test}/                    채택된 음성 16kHz
  review/                               사람 확인용 표본(유형별 음성 + review.csv), 끊어 읽기 표본, 버린 것 일부
  text_plan.jsonl                       합성 전 텍스트 계획 전체
  dropped.jsonl                         합성 후 버린 발화와 사유(음성 없음)
  summary.md, meta.json

실행(학습 서버): docs/model-v2-synth.md §7. 편집 PC 에서는 --text_only 만(모델·TTS 를 불러오지 않는다).
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import mispron_synth as S
import v2_metrics as M

ROOT = Path(__file__).resolve().parent
SR = 16000
REVIEW_TYPES = ("consonant_sub", "vowel_sub", "drop_add", "nonsense", "segmented")


def _split(s):
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "—"


def _f(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "*.py", "configs"],
                                        cwd=ROOT, text=True, stderr=subprocess.DEVNULL).split("\n")
        return commit, [d.strip() for d in dirty if d.strip()]
    except Exception:                                             # noqa: BLE001
        return None, None


# ────────────────────────────────────────────
# 1. 인자
# ────────────────────────────────────────────
def parse_args():
    ap = argparse.ArgumentParser(description="합성 오발음 B2(학습)·T2(시험) 생성")
    ap.add_argument("--config", default=str(S.DEFAULT_CONFIG), help="설정 JSON (유형 확률·교란 개수·필터)")
    ap.add_argument("--confusion_stats", default="",
                    help="혼동 통계 JSON(mispron_confusion_v1). 주면 그 분포로 자모를 바꾼다(설정의 confusion_stats 보다 우선)")
    ap.add_argument("--make", default="train,test", help="만들 것: train(B2), test(T2), 콤마 구분")
    ap.add_argument("--train_engines", default="", help="학습용 TTS 엔진 목록(콤마). 예: melo")
    ap.add_argument("--eval_engines", default="", help="평가용 TTS 엔진 목록(콤마). 학습용과 겹치면 안 된다. 예: gtts")
    ap.add_argument("--t2_manifest", default="",
                    help="B2 만 만들 때 기준 T2 매니페스트. 그 T2 와 문장·단어·교란 어절·엔진이 겹치지 않게 만든다")
    ap.add_argument("--n_train", type=int, default=300, help="학습용 시도 문장 수(0=전부)")
    ap.add_argument("--n_test", type=int, default=300, help="시험용 시도 문장 수(0=전부)")
    ap.add_argument("--train_variants", type=int, default=1, help="학습 문장당 교란 변형 수")
    ap.add_argument("--per_word_train", type=int, default=3, help="학습 단어당 carrier 문장 수")
    ap.add_argument("--per_word_test", type=int, default=6, help="시험 단어당 carrier 문장 수")
    ap.add_argument("--pair_ratio", type=float, default=0.15)
    ap.add_argument("--carrier_test_ratio", type=float, default=0.5, help="carrier 문형 중 시험 몫")
    ap.add_argument("--val_ratio", type=float, default=0.05, help="B2 중 validation 몫(문장 단위)")
    ap.add_argument("--speaker_perturb", choices=["none", "train", "all"], default="train",
                    help="화자 섭동(리샘플링 속도 섭동, 배율은 설정 speaker_perturb.speed_range) 적용 범위")
    ap.add_argument("--recognizers", default="slplab-mfa",
                    help="충실도 확인 인식기(eval_v2 의 CTC 모델, 콤마). slplab-mfa(Apache-2.0)·slplab-l2(라이선스 표기 없음)")
    ap.add_argument("--filter_recognizer", default="", help="버림 판정에 쓸 인식기(기본: 목록의 첫째)")
    ap.add_argument("--min_agreement", type=float, default=None, help="설정 filter.min_agreement 덮어쓰기")
    ap.add_argument("--drop_concealed", choices=["config", "on", "off"], default="config",
                    help="인식기가 교란 자리를 기대 발음으로 들은 발화를 버릴지(설정 filter.drop_concealed 덮어쓰기)")
    ap.add_argument("--review_per_type", type=int, default=10, help="확인용 표본: 유형별 채택 발화 수")
    ap.add_argument("--review_dropped_per_type", type=int, default=5, help="확인용 표본: 유형별 버린 발화 수")
    ap.add_argument("--review_segmented", type=int, default=10,
                    help="끊어 읽기가 꺼져 있을 때 엔진별로 만들 확인용 표본 수(매니페스트에는 안 넣는다)")
    ap.add_argument("--lexicon_jsonl", default="",
                    help="무의미 음절열의 '실제 단어' 검사에 쓸 문장 JSONL(transcript 필드, 콤마). 예: zeroth_dataset/train.jsonl")
    ap.add_argument("--lexicon_txt", default="", help="같은 용도의 단어·문장 목록 텍스트(줄마다 하나, 콤마)")
    ap.add_argument("--out_root", default="data_v2/synth_mispron")
    ap.add_argument("--run_name", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--require_g2pk", action="store_true", help="g2pk(MeCab)가 없으면 멈춘다")
    ap.add_argument("--text_only", action="store_true", help="텍스트 단계까지만(합성·인식기 없음)")
    ap.add_argument("--t2_audit_n", type=int, default=50,
                    help="T2 라벨 노이즈 표본 청취 시트의 발화 수(0=만들지 않음). 결과는 t2_audit.py apply 로 반영")
    ap.add_argument("--install_t2", action="store_true", help="T2 를 data_v2/testsets/T2.jsonl 로 복사")
    ap.add_argument("--force", action="store_true", help="--install_t2 가 기존 T2 를 덮어쓰게(백업을 남긴다)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_sec", type=float, default=25.0)
    return ap.parse_args()


# ────────────────────────────────────────────
# 2. 어휘 목록 (무의미 음절열 검사)
# ────────────────────────────────────────────
def build_lexicon(args, ctx):
    import loanword_corpus as LC
    texts = LC.all_words() + LC.all_heldout_words()
    tmpl = set(LC.CARRIERS_COMMON) | {t for ts in LC.CARRIERS_BY_CAT.values() for t in ts} \
        | set(LC.CARRIERS_PAIR)
    texts += [LC.render(t, {"w": "", "a": "", "b": ""}) for t in sorted(tmpl)]   # 문형의 한국어 어절만
    forms = texts + [ctx.canonical(t) for t in texts]
    info = {"loanword_corpus": len(texts), "files": []}
    for p in _split(args.lexicon_jsonl):
        p = Path(os.path.expanduser(p))
        if not p.exists():
            raise SystemExit(f"--lexicon_jsonl 파일 없음: {p}")
        trs = [(r.get("transcript") or "").strip() for r in read_jsonl(p)]
        trs = [t for t in trs if t]
        cache = {}
        try:
            from g2p_label_cache import g2p_signature
            cp = p.parent / f".g2p_labels_{g2p_signature()}.json"
            if cp.exists():                       # 학습용 G2P 캐시를 읽기만 한다(쓰지 않는다)
                cache = json.loads(cp.read_text(encoding="utf-8"))
        except Exception as e:                                    # noqa: BLE001
            print(f"  ⚠️ G2P 캐시 읽기 실패({e}) — 직접 계산")
        miss = [t for t in trs if t not in cache]
        if miss:
            print(f"  🔤 어휘 목록 {p.name}: 캐시에 없는 {len(miss):,}문장 G2P 계산(어절 단위, 수 분 걸릴 수 있음)")
        forms += trs + [cache.get(t) or ctx.canonical(t) for t in trs]
        info["files"].append({"path": str(p), "sentences": len(trs), "g2p_cache_hit": len(trs) - len(miss)})
    for p in _split(args.lexicon_txt):
        p = Path(os.path.expanduser(p))
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        forms += lines + [ctx.canonical(t) for t in lines]
        info["files"].append({"path": str(p), "lines": len(lines)})
    bg = S.lexicon_bigrams(forms)
    info["bigrams"] = len(bg)
    return bg, info


# ────────────────────────────────────────────
# 3. 합성·인식기
# ────────────────────────────────────────────
class Synth:
    """prepare_loanword_tts 의 TTS 백엔드를 엔진별로 불러 합성 단위(tts_units)를 이어 붙인다."""

    def __init__(self, names, engine_cfg=None):
        engine_cfg = engine_cfg or {}
        self.backends = {}
        self.last_voice = None
        for n in names:
            print(f"🔊 TTS 엔진 로딩: {n}")
            if n == "gcloud":                    # Google Cloud TTS — 음성(화자) 여러 개 중 발화마다 하나
                from tts_gcloud import GCloudBackend
                c = engine_cfg.get("gcloud") or {}
                self.backends[n] = GCloudBackend(c.get("voices") or [], c.get("speaking_rate", 1.0),
                                                 allowed_tiers=tuple(c.get("allowed_tiers") or ("Standard", "Wavenet")))
            else:
                from prepare_loanword_tts import make_backend
                self.backends[n] = make_backend(n)

    def _unit(self, name, text, retries=2, voice=None):
        for k in range(retries + 1):
            try:
                b = self.backends[name]
                return b.synth(text, voice=voice) if voice else b.synth(text)
            except Exception:                                     # noqa: BLE001
                if k == retries:
                    raise
                time.sleep(1.5 * (k + 1))                        # gtts 일시 오류 대비

    def render(self, name, units, seg_cfg, rng):
        """합성 단위를 이어 붙인다. 음성을 고를 수 있는 엔진은 발화마다 하나를 골라 self.last_voice 에 남긴다."""
        import numpy as np
        voices = getattr(self.backends[name], "voices", None)
        voice = rng.choice(voices) if voices else None
        self.last_voice = voice
        if len(units) == 1:
            return self._unit(name, units[0]["text"], voice=voice), []
        import librosa
        pieces, gaps, prev = [], [], None
        for u in units:
            wav = self._unit(name, u["text"], voice=voice)
            wav, _ = librosa.effects.trim(wav, top_db=float(seg_cfg["trim_top_db"]))
            if prev is not None:
                same = u["group"] is not None and u["group"] == prev["group"]
                g = rng.uniform(*seg_cfg["gap_ms"]) if same else float(seg_cfg["join_gap_ms"])
                gaps.append(round(g, 1))
                pieces.append(np.zeros(int(SR * g / 1000), dtype=np.float32))
            pieces.append(wav.astype(np.float32))
            prev = u
        pad = np.zeros(int(SR * 0.1), dtype=np.float32)
        y = np.concatenate([pad] + pieces + [pad])
        peak = float(np.max(np.abs(y))) or 1.0
        return (0.95 * y / peak).astype(np.float32), gaps


def speed_perturb(y, factor):
    """리샘플링 속도 섭동: SR×factor 로 녹음된 것으로 보고 SR 로 다시 표본화한다.
    factor > 1 이면 짧아지고 음높이가 오른다. 위상 보코더(librosa pitch_shift·time_stretch)를 쓰지 않는다 —
    그 방식은 16kHz 음성에서 인식기 일치도를 0.94 → 0.56 으로 떨어뜨렸다(docs/model-v2-synth.md §9)."""
    import librosa
    import numpy as np
    return librosa.resample(y, orig_sr=int(round(SR * factor)), target_sr=SR).astype(np.float32)


def load_recognizers(names, device):
    from eval_v2 import MODEL_REGISTRY, CTCAdapter
    out = {}
    for n in names:
        spec = MODEL_REGISTRY.get(n)
        if not spec or spec["kind"] != "ctc":
            raise SystemExit(f"인식기는 eval_v2 에 등록된 CTC 모델만 쓸 수 있다: {n!r} (slplab-mfa, slplab-l2)")
        print(f"👂 인식기 로딩: {n} @ {spec.get('revision', '')[:7]}")
        out[n] = (CTCAdapter(dict(spec), device), spec)
    return out


class Reservoir:
    """유형별로 무작위 k 개만 남긴다(버린 발화의 음성은 이것만 저장)."""

    def __init__(self, k, seed):
        self.k, self.rng, self.seen, self.keep = k, S.item_rng(seed, "reservoir"), Counter(), defaultdict(list)

    def add(self, key, obj):
        if self.k <= 0:
            return
        self.seen[key] += 1
        if len(self.keep[key]) < self.k:
            self.keep[key].append(obj)
        else:
            j = self.rng.randrange(self.seen[key])
            if j < self.k:
                self.keep[key][j] = obj


def review_key(perts):
    ts = sorted({p["type"] for p in perts})
    return ts[0] if len(ts) == 1 and len(perts) == 1 else ("none" if not ts else "multi")


def run_synthesis(items, args, cfg, engines, out_dir, merge, flt, ctx):
    import numpy as np
    import soundfile as sf
    import torch
    try:
        from tqdm import tqdm
    except ImportError:                                           # pragma: no cover
        def tqdm(x, **_k):
            return x

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    names = sorted({e for es in engines.values() for e in es})
    synth = Synth(names, cfg.get("engines"))
    rec_names = _split(args.recognizers)
    recogs = load_recognizers(rec_names, device)
    filt = args.filter_recognizer or rec_names[0]
    if filt not in recogs:
        raise SystemExit(f"--filter_recognizer {filt!r} 가 --recognizers 에 없다")

    rows = {"train": [], "test": []}
    outcomes, dropped = [], []
    reservoir = Reservoir(args.review_dropped_per_type, args.seed)

    def synth_one(it, split, engine_list, rng):
        engine = rng.choice(engine_list)
        audio, gaps = synth.render(engine, it["tts_units"], cfg["segmented"], rng)
        sp = None
        if args.speaker_perturb == "all" or (args.speaker_perturb == "train" and split == "train"):
            factor = S.sample_speed(rng, cfg)
            audio = speed_perturb(np.asarray(audio, dtype=np.float32), factor)
            sp = {"method": "speed", "factor": factor}
        return engine, np.asarray(audio, dtype=np.float32), gaps, sp

    def judge_all(it, audio):
        res = {}
        for n, (ad, _spec) in recogs.items():
            out = ad(audio)
            j = S.judge_recognition(it["canonical"], it["label"], out["jamo"], flt["min_agreement"],
                                    flt["drop_concealed"], merge)
            j["unmapped"] = len(out["unmapped"])
            res[n] = j
        return res

    for it in tqdm(items, desc="합성·인식"):
        split = it["split"]
        rng = S.item_rng(args.seed, "synth", it["id"])
        base = {"id": it["id"], "split": split, "perturbations": it["perturbations"]}
        try:
            engine, audio, gaps, sp = synth_one(it, split, engines[split], rng)
        except Exception as e:                                    # noqa: BLE001
            outcomes.append({**base, "status": "synth_fail", "error": f"{type(e).__name__}: {e}"})
            if sum(o["status"] == "synth_fail" for o in outcomes) <= 5:
                print(f"  ⚠️ 합성 실패 {it['id']} {it['label']!r}: {e}")
            continue
        dur = len(audio) / SR
        if not 0.3 <= dur <= args.max_sec:
            outcomes.append({**base, "status": "synth_fail", "error": f"길이 {dur:.2f}초", "engine": engine})
            continue
        js = judge_all(it, audio)
        j = js[filt]
        status = "kept" if j["keep"] else "dropped"
        outcomes.append({**base, "status": status, "engine": engine, "reasons": j["reasons"],
                         "agreement": j["agreement"], "verdicts": j["verdicts"],
                         "l1_visible": j["l1_visible"],
                         "others": {n: {"keep": x["keep"], "agreement": x["agreement"]}
                                    for n, x in js.items() if n != filt}})
        row = {
            "id": it["id"], "wav_path": None, "duration": round(dur, 3),
            "transcript": it["transcript"], "canonical": it["canonical"], "label": it["label"],
            "label_type": S.LABEL_TYPE, "source": S.SOURCE, "speaker_id": f"tts:{engine}" + (f":{synth.last_voice}" if synth.last_voice else ""),
            "tts_voice": synth.last_voice,
            "tts_engine": engine, "n_errors": it["n_errors"], "perturbations": it["perturbations"],
            "words": it["words"], "tts_units": [u["text"] for u in it["tts_units"]],
            "tts_gaps_ms": gaps, "speaker_perturb": sp,
            "recognizer": {n: {k: x[k] for k in ("agreement", "agreement_canonical", "verdicts",
                                                    "hyp_l1", "unmapped")} for n, x in js.items()},
        }
        if status == "kept":
            wav_path = (out_dir / "wavs" / split / f"{it['id']}.wav").resolve()
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(wav_path), audio, SR)
            row["wav_path"] = str(wav_path)
            rows[split].append(row)
        else:
            row["drop_reasons"] = j["reasons"]
            row["split"] = split
            dropped.append(row)
            reservoir.add(review_key(it["perturbations"]), (row, audio))

    # 끊어 읽기 확인용 표본 (설정에서 꺼져 있을 때만, 매니페스트에는 넣지 않는다)
    seg_samples = []
    if cfg["type_weights"].get("segmented", 0) == 0 and args.review_segmented > 0:
        for split in ("train", "test"):
            if not engines.get(split):
                continue
            src = [it for it in items if it["split"] == split]
            for engine in engines[split]:
                n_ok, tally = 0, S.new_tally()
                for k, it in enumerate(src):
                    if n_ok >= args.review_segmented:
                        break
                    rng = S.item_rng(args.seed, "segreview", split, engine, k)
                    p = S.plan_sentence(it["transcript"], it["words"], 1, ctx, rng, tally,
                                        type_weights={"segmented": 1.0})
                    if not p:
                        continue
                    try:
                        audio, gaps = synth.render(engine, p["tts_units"], cfg["segmented"], rng)
                    except Exception as e:                        # noqa: BLE001
                        print(f"  ⚠️ 끊어 읽기 표본 합성 실패: {e}")
                        continue
                    audio = np.asarray(audio, dtype=np.float32)
                    j = judge_all(p, audio)[filt]
                    n_ok += 1
                    seg_samples.append(({**p, "id": f"seg_{split}_{engine}_{n_ok:02d}",
                                         "tts_engine": engine, "tts_gaps_ms": gaps, "split": split,
                                         "recognizer": {filt: j}}, audio))
    usage = {n: dict(b.chars) for n, b in synth.backends.items() if getattr(b, "chars", None)}
    return rows, outcomes, dropped, reservoir, seg_samples, usage


# ────────────────────────────────────────────
# 4. 확인용 표본 폴더
# ────────────────────────────────────────────
REVIEW_COLS = ["파일", "구분", "유형", "세부 유형", "분할", "엔진", "의도한 글자열(라벨)", "기대 발음",
               "바뀐 자리", "합성 단위", "인식기 출력(L1 자모)", "일치도", "인식기 자리 판정", "버린 사유",
               "들어 보니(O/X)", "메모"]


def build_review(out_dir, rows, reservoir, seg_samples, args, filt):
    import soundfile as sf
    rdir = out_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    table, counts = [], Counter()
    rng = S.item_rng(args.seed, "review")

    def add(kind, folder, k, row, src_wav=None, audio=None):
        perts = row.get("perturbations") or []
        typ = review_key(perts)
        sub = ",".join(sorted({p.get("subtype", "") for p in perts}))
        name = f"{k:02d}_{row.get('split', '')}_{row.get('tts_engine', '')}_{row['id']}.wav"
        dst = rdir / folder / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src_wav:
            shutil.copyfile(src_wav, dst)
        else:
            sf.write(str(dst), audio, SR)
        rec = (row.get("recognizer") or {}).get(filt) or {}
        table.append({
            "파일": str(dst.relative_to(rdir)).replace("\\", "/"), "구분": kind,
            "유형": S.TYPE_KO.get(typ, typ), "세부 유형": sub, "분할": row.get("split", ""),
            "엔진": row.get("tts_engine", ""), "의도한 글자열(라벨)": row["label"],
            "기대 발음": row["canonical"], "바뀐 자리": S.describe_records(row["canonical"], perts),
            "합성 단위": " | ".join(u if isinstance(u, str) else u["text"] for u in row.get("tts_units") or []),
            "인식기 출력(L1 자모)": rec.get("hyp_l1", ""), "일치도": rec.get("agreement", ""),
            "인식기 자리 판정": ",".join(rec.get("verdicts") or []),
            "버린 사유": ",".join(row.get("drop_reasons") or []), "들어 보니(O/X)": "", "메모": ""})
        counts[f"{kind}/{folder}"] += 1

    by_type = defaultdict(list)
    for split in ("test", "train"):
        for r in rows[split]:
            if r["n_errors"] == 1:
                by_type[r["perturbations"][0]["type"]].append({**r, "split": split})
    for typ in REVIEW_TYPES:
        pool = sorted(by_type.get(typ, []), key=lambda r: r["id"])
        for k, r in enumerate(rng.sample(pool, min(args.review_per_type, len(pool))), 1):
            add("채택", typ, k, r, src_wav=r["wav_path"])
    for key in sorted(reservoir.keep):
        for k, (r, audio) in enumerate(reservoir.keep[key], 1):
            add("버림", f"_dropped/{key}", k, r, audio=audio)
    for k, (p, audio) in enumerate(seg_samples, 1):
        add("끊어 읽기 표본(매니페스트 밖)", f"segmented_sample/{p['tts_engine']}", k, p, audio=audio)

    with open(rdir / "review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLS)
        w.writeheader()
        w.writerows(table)
    (rdir / "README.txt").write_text(
        "합성 오발음 확인용 표본 (make_synth_mispron.py)\n"
        "- review.csv 를 엑셀로 열고, 음성 파일을 들으며 '들어 보니(O/X)' 칸을 채운다.\n"
        "  O = 의도한 글자열(라벨)대로 들린다, X = 다르게 들린다(메모에 들린 대로 적기).\n"
        "- <유형>/ : 채택된 교란 1개짜리 발화. _dropped/<유형>/ : 인식기 필터가 버린 발화 일부.\n"
        "- segmented_sample/<엔진>/ : 끊어 읽기 표본(학습·시험 매니페스트에는 없음). 켤지 판단용.\n"
        "- 이 폴더는 자체 문장·TTS 합성음이라 AI Hub 데이터가 없다. PC 로 옮겨 들어도 되나 커밋하지 않는다.\n",
        encoding="utf-8")
    return dict(counts)


# ────────────────────────────────────────────
# 5. 요약
# ────────────────────────────────────────────
TALLY_COLS = [("tried", "후보 시도"), ("g2p_reject", "G2P 비고정"), ("split_reject", "분리 규칙"),
              ("lexicon_reject", "실제 단어"), ("placed", "심음"), ("no_candidate", "후보 없음"),
              ("exhausted", "후보 다 걸림")]
SENT_KO = {"attempted": "시도", "planned": "계획됨", "placement_failed": "교란 배치 실패",
           "canonical_not_fixed": "기대 발음이 G2P 고정점 아님", "no_eligible_eojeol": "교란 가능 어절 없음",
           "split_conflict": "시험셋과 겹쳐 뺌", "duplicate_variant": "변형 중복",
           "eojeol_count_mismatch": "어절 수 불일치", "no_hangul": "한글 없음"}


def text_tables(plan, make):
    L = ["### 표 1. 텍스트 단계 (합성 전) — 유형별 후보 시도와 걸린 이유", "",
         "후보 하나가 걸리면 다른 후보·유형으로 다시 뽑는다(버린 발화가 아니라 시도 횟수다). "
         "무의미 음절열의 '후보 시도'는 뽑아 본 음절열 수다.", "",
         "| 분할 | 유형 | " + " | ".join(k for _, k in TALLY_COLS) + " | G2P 비고정 비율 |",
         "|---|---|" + "---:|" * (len(TALLY_COLS) + 1)]
    for split in ("test", "train"):
        if split not in make:
            continue
        t = plan["tally"][split]
        for typ in S.TYPES:
            c = t.get(typ, Counter())
            if not sum(c.values()):
                continue
            L.append(f"| {split} | {S.TYPE_KO[typ]} | " + " | ".join(str(c.get(k, 0)) for k, _ in TALLY_COLS)
                     + f" | {_pct(c.get('g2p_reject', 0), c.get('tried', 0))} |")
    L.append("")
    for split in ("test", "train"):
        if split in make:
            s = plan["tally"][split].get("_sent", Counter())
            L.append(f"- {split} 문장: " + ", ".join(f"{SENT_KO.get(k, k)} {v}" for k, v in sorted(s.items())))
    return L


def synth_tables(outcomes, rec_name, flt, make):
    counts, agrees, verds = S.drop_table(outcomes)
    L = [f"### 표 2. 합성 후 폐기 — 유형별 (인식기 {rec_name}, 일치도 기준 {flt['min_agreement']:.2f}, "
         f"은폐 폐기 {'켬' if flt['drop_concealed'] else '끔'})", "",
         "여러 유형이 든 학습 발화는 유형마다 한 번씩 센다('전체'는 발화 단위). 폐기율 = 폐기 ÷ 합성. "
         "'(오류 없음)'은 교란이 없는 발화로, 인식기 자체의 어긋남(필터의 바닥 폐기율)을 보여 준다.", "",
         "| 분할 | 유형 | 합성 실패 | 합성 | 일치도 미달 | 은폐 | 폐기 | **폐기율** | 채택 | 일치도 p10 / p50 / p90 | L1 검증 불가 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for split in ("test", "train"):
        if split not in make:
            continue
        for typ in list(S.TYPES) + ["none", "__all__"]:
            c = counts.get((split, typ))
            if not c:
                continue
            a = agrees.get((split, typ), [])
            q = " / ".join(_f(S.quantile(a, x)) for x in (0.1, 0.5, 0.9))
            name = "**전체**" if typ == "__all__" else S.TYPE_KO[typ]
            L.append(f"| {split} | {name} | {c['synth_fail']} | {c['synth']} | {c['low_agreement']} | "
                     f"{c['concealed']} | {c['dropped']} | **{_pct(c['dropped'], c['synth'])}** | {c['kept']} | "
                     f"{q} | {c['l1_invisible']} |")
    L += ["", "### 표 3. 인식기가 교란 자리를 어떻게 들었나 (교란 1개 발화, 폐기 전)", "",
          "보존 = 의도한 오류대로, 은폐 = 기대 발음으로(TTS 가 오류를 되돌렸거나 인식기가 고쳐 들음), "
          "오인식 = 둘 다 아님. L1(위치 없는 자모)이라 연음·끊어 읽기·병합 모음 차이는 보이지 않는다.", "",
          "| 분할 | 유형 | 자리 | 보존 | 은폐 | 오인식 | L1 검증 불가 발화 |", "|---|---|---:|---:|---:|---:|---:|"]
    for split in ("test", "train"):
        for typ in S.TYPES:
            v = verds.get((split, typ))
            if not v:
                continue
            n = v[M.PRESERVED] + v[M.CONCEALED] + v[M.MISRECOGNIZED]
            L.append(f"| {split} | {S.TYPE_KO[typ]} | {n} | {_pct(v[M.PRESERVED], n)} | "
                     f"{_pct(v[M.CONCEALED], n)} | {_pct(v[M.MISRECOGNIZED], n)} | {v['l1_invisible']} |")
    return L


def write_summary(path, meta, plan, outcomes, rows, review_counts, make, flt, rec_name):
    L = [f"# 합성 오발음 생성 요약 — {meta['run_name']}", ""]
    g = meta["git"]
    dirty = f" (커밋 안 된 변경: {', '.join(g['dirty'])})" if g.get("dirty") else ""
    L += ["## 실행 정보", "", "| 항목 | 값 |", "|---|---|",
          f"| 시각 | {meta['started']} ~ {meta.get('finished', '')} |",
          f"| 코드 | `{g.get('commit')}`{dirty} |",
          f"| 설정 | `{meta['config_path']}` (sha {meta['config_sha']}) |",
          f"| 혼동 통계 | {meta.get('confusion_stats') or '없음 (규칙표 균등)'} |",
          f"| 유형 가중치(실제 적용) | {', '.join(f'{S.TYPE_KO[k]} {v:g}' for k, v in meta['type_weights'].items())} |",
          f"| G2P | {meta['g2p']['engine']} / 규약 {meta['g2p']['signature']} |",
          f"| 학습용 엔진 | {', '.join(meta['engines'].get('train') or []) or '—'} |",
          f"| 평가용 엔진 | {', '.join(meta['engines'].get('test') or []) or '—'} |",
          f"| 인식기(필터) | {rec_name} · 기준 일치도 {flt['min_agreement']:.2f}, 은폐 폐기 "
          f"{'켬' if flt['drop_concealed'] else '끔'}, L1 병합 `{flt['l1_merge']}` |",
          f"| TTS 사용량(보낸 글자 수) | "
          f"{'; '.join(f'{e}: ' + ', '.join(f'{t} {n:,}' for t, n in u.items()) for e, u in (meta.get('tts_usage_chars') or {}).items()) or '—'} |",
          f"| 화자 섭동 | {meta['args']['speaker_perturb']} · 속도 섭동 "
          f"{meta['config']['speaker_perturb']['speed_range']} (리샘플링) |",
          f"| 시드 | {meta['args']['seed']} |",
          f"| 어휘 목록(무의미 음절) | bigram {meta['lexicon'].get('bigrams', 0):,}개, "
          f"{', '.join(Path(x['path']).name for x in meta['lexicon'].get('files', [])) or '외래어 코퍼스만'} |", ""]
    L += ["## 결과 개수", "", "| 분할 | 시도 문장 | 텍스트 계획 | 합성 성공 | 채택 | 매니페스트 |", "|---|---:|---:|---:|---:|---|"]
    for split in ("test", "train"):
        if split not in make:
            continue
        s = plan["tally"][split]["_sent"]
        oc = [o for o in outcomes if o["split"] == split]
        ok = sum(o["status"] != "synth_fail" for o in oc)
        kept = sum(o["status"] == "kept" for o in oc)
        man = meta["outputs"].get(split, "")
        L.append(f"| {split} | {s.get('attempted', 0)} | {s.get('planned', 0)} | {ok if oc else '—'} | "
                 f"{kept if oc else '—'} | {man} |")
    L.append("")
    if outcomes:
        L += synth_tables(outcomes, rec_name, flt, make) + [""]
    L += text_tables(plan, make) + [""]
    L += ["### 교란 개수·세부 유형 (채택 기준, 텍스트 전용 실행이면 계획 기준)", ""]
    for split in ("test", "train"):
        rs = rows.get(split) if outcomes else [i for i in plan["items"] if i["split"] == split]
        if split not in make or not rs:
            continue
        nd = Counter(r["n_errors"] for r in rs)
        sub = Counter(f"{S.TYPE_KO[p['type']]}/{p['subtype']}" for r in rs for p in r["perturbations"])
        L.append(f"- {split}: 발화 {len(rs)} · 교란 개수 " + ", ".join(f"{k}개 {v}" for k, v in sorted(nd.items())))
        L.append("  - 세부 유형: " + ", ".join(f"{k} {v}" for k, v in sorted(sub.items())))
    L += ["", "## 분리 규칙", ""]
    chk = meta.get("split_check") or {}
    if chk.get("ok"):
        i = chk["info"]
        L.append(f"- 통과: 학습 {i['train_rows']}행(단어 {i['train_words']}) · 시험 {i['test_rows']}행"
                 f"(단어 {i['test_words']}, 교란 어절 {i['test_sites']}) · 엔진 배타 "
                 f"{'확인' if chk.get('engines') else '미확인(텍스트 전용)'}")
    else:
        L.append(f"- **위반**: {chk.get('error', '확인 안 함')}")
    L.append(f"- carrier 문형: 학습 {meta['carrier_counts']['train']}개 / 시험 {meta['carrier_counts']['test']}개 "
             f"(겹침 없음), 학습 쪽 어절(정서법·발음형) {plan['info'].get('train_universe_eojeols', 0):,}개 밖에서만 시험 교란")
    if meta["outputs"].get("t2_audit"):
        L += ["", "## T2 라벨 노이즈 표본 청취", "",
              f"{meta['outputs']['t2_audit']} — '들어 보니(O/X)'를 채운 뒤 "
              "`python t2_audit.py apply --t2 <T2.jsonl> --sheet <t2_audit.csv>` 로 T2.meta.json 에 반영한다. "
              "평가 요약에 은폐율 바닥값으로 표시된다(docs/model-v2-synth.md §8-1)."]
    if review_counts:
        L += ["", "## 확인용 표본", "", f"`{meta['outputs'].get('review', '')}` — review.csv 의 '들어 보니' 칸을 채운다.", ""]
        L += [f"- {k}: {v}개" for k, v in sorted(review_counts.items())]
    L += ["", "## 주의", "",
          "- 인식기 판정은 L1(위치 없는 자모)이다. 끊어 읽기(연음 차이)와 L1 병합 모음 쌍은 검증되지 않아 사람이 들어 확인한다.",
          "- '은폐'로 버린 발화에는 TTS 가 오류를 되돌린 것과, 인식기가 기대 발음 쪽으로 고쳐 들은 것이 섞여 있다. "
          "_dropped/ 표본을 들어 어느 쪽인지 본다.",
          "- B2 는 --apply_g2p 로 읽으면 라벨이 transcript 에서 다시 만들어져 오발음 라벨이 지워진다(CLAUDE.md 라벨 규약 v2)."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ────────────────────────────────────────────
# 6. 메인
# ────────────────────────────────────────────
def main():
    args = parse_args()
    started = datetime.datetime.now().isoformat(timespec="seconds")
    make = set(_split(args.make))
    if not make or not make <= {"train", "test"}:
        raise SystemExit(f"--make 는 train, test 중에서: {args.make!r}")

    try:
        cfg, warns = S.load_config(args.config)
    except S.ConfigError as e:
        raise SystemExit(f"❌ 설정 오류: {e}")
    for w in warns:
        print(f"  ⚠️ 설정: {w}")
    flt = cfg["filter"]
    if args.min_agreement is not None:
        flt["min_agreement"] = args.min_agreement
    if args.drop_concealed != "config":
        flt["drop_concealed"] = args.drop_concealed == "on"
    merge = M.parse_merge(flt["l1_merge"])
    stats_path = args.confusion_stats or cfg.get("confusion_stats") or ""
    stats = S.load_confusion(os.path.expanduser(stats_path)) if stats_path else None

    # 엔진 규칙 — 무거운 것을 불러오기 전에 멈춘다
    train_engines, eval_engines = _split(args.train_engines), _split(args.eval_engines)
    t2_rows, t2_meta = None, {}
    if "train" in make and "test" not in make:
        if not args.t2_manifest:
            raise SystemExit("❌ B2 만 만들 때는 --t2_manifest 로 기준 T2 를 준다(계획서 §2: 시험셋을 먼저 만든다)")
        t2_rows = read_jsonl(os.path.expanduser(args.t2_manifest))
        mp = Path(os.path.expanduser(args.t2_manifest)).with_suffix(".meta.json")
        t2_meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        eval_engines = sorted({r.get("tts_engine") for r in t2_rows if r.get("tts_engine")})
        print(f"📎 기준 T2: {args.t2_manifest} ({len(t2_rows)}행, 엔진 {eval_engines})")
    try:
        S.validate_engines(train_engines if "train" in make else [], eval_engines,
                           need_train="train" in make and not args.text_only,
                           need_eval="test" in make and not args.text_only)
    except S.EngineRuleError as e:
        raise SystemExit(f"❌ TTS 엔진 규칙 위반 — 멈춘다:\n{e}")

    run_name = args.run_name or datetime.datetime.now().strftime("%Y%m%d-%H%M")
    out_dir = Path(args.out_root) / run_name
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"❌ 출력 폴더가 이미 있다: {out_dir} — 다른 --run_name 을 쓴다")
    out_dir.mkdir(parents=True, exist_ok=True)

    # G2P
    from g2p_label_cache import _engine_name, g2p_signature
    from korean_g2p_nomecab import load_g2p
    g2p_engine = _engine_name()
    if g2p_engine != "g2pk":
        msg = "⚠️ g2pk 를 불러오지 못해 폴백 G2P 로 만든다 — 학습 라벨 규약과 다를 수 있다"
        if args.require_g2pk:
            raise SystemExit(msg)
        print(msg)
    ctx = S.PerturbContext(cfg, load_g2p(), stats=stats)
    ctx.lexicon, lex_info = build_lexicon(args, ctx)

    # 1. 텍스트 단계
    print("📝 텍스트 단계")
    plan = S.build_text_plan(ctx, make=tuple(sorted(make)), seed=args.seed, n_train=args.n_train,
                             n_test=args.n_test, train_variants=args.train_variants,
                             per_word_train=args.per_word_train, per_word_test=args.per_word_test,
                             pair_ratio=args.pair_ratio, carrier_test_ratio=args.carrier_test_ratio,
                             carrier_split=t2_meta.get("carrier_split"), t2_rows=t2_rows)
    items = plan["items"]
    write_jsonl(out_dir / "text_plan.jsonl", items)
    for split in sorted(make):
        n = sum(i["split"] == split for i in items)
        print(f"   {split}: {n}개 계획 ({dict(plan['tally'][split]['_sent'])})")

    commit, dirty = git_info()
    cs = plan["carrier_split"]
    meta = {
        "run_name": run_name, "started": started, "args": vars(args),
        "git": {"commit": commit, "dirty": dirty},
        "config_path": str(Path(args.config)), "config_sha": _sha(args.config), "config": cfg,
        "confusion_stats": (f"{stats_path} (sha {_sha(os.path.expanduser(stats_path))}, "
                            f"{stats.get('source', '')})") if stats else None,
        "type_weights": ctx.type_weights,
        "g2p": {"engine": g2p_engine, "signature": g2p_signature()},
        "engines": {"train": train_engines if "train" in make else [],
                    "test": eval_engines,
                    "licenses": {e: S.ENGINE_LICENSES.get(e) for e in set(train_engines) | set(eval_engines)}},
        "carrier_split": cs,
        "carrier_counts": {k: len(set(v["common"]) | {t for ts in v["by_cat"].values() for t in ts} | set(v["pair"]))
                           for k, v in cs.items()},
        "lexicon": lex_info, "plan_info": plan["info"],
        "tally": {sp: {k: dict(v) for k, v in t.items()} for sp, t in plan["tally"].items()},
        "outputs": {},
    }

    rec_name = args.filter_recognizer or (_split(args.recognizers) or ["?"])[0]
    outcomes, rows, review_counts = [], {"train": [], "test": []}, {}
    if args.text_only:
        tr = [i for i in items if i["split"] == "train"]
        te = [i for i in items if i["split"] == "test"] or (t2_rows or [])
        try:
            meta["split_check"] = {"ok": True, "engines": False,
                                   "info": S.check_split(tr, te, check_engines=False)}
        except S.SplitRuleError as e:
            meta["split_check"] = {"ok": False, "error": str(e)}
        meta["outputs"] = {"text_plan": str(out_dir / "text_plan.jsonl")}
    else:
        # 실제로 합성할 분할의 엔진만 불러온다(B2 만 만들 때 T2 의 gcloud 키가 필요 없게)
        engines = {"train": train_engines if "train" in make else [], "test": eval_engines if "test" in make else []}
        rows, outcomes, dropped, reservoir, seg_samples, usage = run_synthesis(
            items, args, cfg, engines, out_dir, merge, flt, ctx)
        meta["tts_usage_chars"] = usage
        write_jsonl(out_dir / "dropped.jsonl", dropped)
        train_rows, test_rows = rows["train"], rows["test"] if "test" in make else (t2_rows or [])
        try:
            meta["split_check"] = {"ok": True, "engines": True, "info": S.check_split(train_rows, test_rows)}
        except S.SplitRuleError as e:
            meta["split_check"] = {"ok": False, "error": str(e)}
            print(f"❌ {e}")
        if meta["split_check"]["ok"]:
            if "train" in make:
                sents = sorted({r["transcript"] for r in train_rows})
                vrng = S.item_rng(args.seed, "val")
                val_s = set(vrng.sample(sents, int(round(len(sents) * args.val_ratio))))
                write_jsonl(out_dir / "B2" / "train.jsonl", [r for r in train_rows if r["transcript"] not in val_s])
                write_jsonl(out_dir / "B2" / "validation.jsonl", [r for r in train_rows if r["transcript"] in val_s])
                meta["outputs"]["train"] = f"B2/train.jsonl {sum(r['transcript'] not in val_s for r in train_rows)} · " \
                                           f"validation.jsonl {sum(r['transcript'] in val_s for r in train_rows)}"
            if "test" in make:
                t2 = out_dir / "T2.jsonl"
                write_jsonl(t2, test_rows)
                t2_meta_out = {
                    "testset": "T2", "created": started, "run_dir": str(out_dir.resolve()), "n": len(test_rows),
                    "desc": "합성 오발음 + 무의미 음절 (정답 = 심은 글자열), 발화당 교란 1개",
                    "eval_engines": eval_engines, "g2p_engine": g2p_engine, "g2p_signature": g2p_signature(),
                    "config_sha": meta["config_sha"], "git_commit": commit, "recognizer": rec_name,
                    "filter": flt, "carrier_split": cs, "words": sorted({w for r in test_rows for w in r["words"]}),
                    "manifest_sha256": _sha(t2),
                }
                t2.with_suffix(".meta.json").write_text(json.dumps(t2_meta_out, ensure_ascii=False, indent=1),
                                                        encoding="utf-8")
                meta["outputs"]["test"] = f"T2.jsonl {len(test_rows)}"
                if args.t2_audit_n > 0:
                    import t2_audit
                    sheet = t2_audit.make_sheet(t2, args.t2_audit_n, args.seed)
                    meta["outputs"]["t2_audit"] = f"`{sheet}` ({min(args.t2_audit_n, len(test_rows))}개)"
                if args.install_t2:
                    install_t2(t2, args.force)
        review_counts = build_review(out_dir, rows, reservoir, seg_samples, args, rec_name)
        meta["outputs"]["review"] = str(out_dir / "review")

    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    write_summary(out_dir / "summary.md", meta, plan, outcomes, rows, review_counts, make, flt, rec_name)
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str),
                                       encoding="utf-8")
    print(f"\n✅ {out_dir}/summary.md")
    if not meta.get("split_check", {}).get("ok", True):
        sys.exit(1)


def install_t2(src, force):
    dst = Path("data_v2/testsets/T2.jsonl")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not force:
            print(f"  ⚠️ {dst} 가 이미 있어 복사하지 않았다(--force 면 백업 후 교체)")
            return
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        for p in (dst, dst.with_suffix(".meta.json")):
            if p.exists():
                p.rename(p.with_name(p.name + f".bak-{stamp}"))
    shutil.copyfile(src, dst)
    shutil.copyfile(src.with_suffix(".meta.json"), dst.with_suffix(".meta.json"))
    print(f"  📌 T2 설치: {dst}")


if __name__ == "__main__":
    main()

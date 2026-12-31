"""
eval_v2.py — model-v2 평가 도구 (Phase 1 기준선, 이후 모든 학습의 합격 판정)
=============================================================================
기준: docs/model-v2-plan.md §1(지표)·§2(시험셋)·§3.1(라벨 규약 v2)
사용법·지표 정의: docs/model-v2-eval.md

하는 일
  - 시험셋 매니페스트 data_v2/testsets/<ID>.jsonl 을 읽어 모델별·시험셋별·조건별 지표를 낸다.
    매니페스트가 없는 시험셋은 "건너뜀"으로 적는다. 파일이 생기면 코드 수정 없이 평가된다.
  - 지표(v2_metrics.py): CER, JER-L2(초·중·종 구분), JER-L1(위치 없는 자모),
    보존율·은폐율·오인식률(canonical ≠ label 인 자리), 소음 조건별 JER,
    noise-only 환각과 앱 confidenceFloor 마진.
  - 소음 조건(T5): --noisy_testsets 의 시험셋에 MUSAN 소음·babble 을 섞는다.
    혼합은 diagnose_farfield_baseline.py 의 degrade()(= FarFieldAugmentor._add_noise)와
    mix_babble() 을 그대로 쓴다. (시드, 시험셋, 조건, 발화 ID)로 시드를 정해
    모델 간·재실행 간·표본 수가 달라도 같은 발화에는 같은 오디오가 들어간다.
  - Whisper 디코딩은 diagnose_farfield_baseline.GreedyDecoder(neutral=True) = 앱 일치 디코딩
    (greedy, temperature 0, repetition_penalty=1.0, no_repeat_ngram_size=0, ko/transcribe).
    단 첫 토큰 종료(EOT)는 옛 기록과 비교하려고 막아 둔다. 앱은 막지 않으므로(suppressBlank=false),
    종료를 허용했을 때의 noise-only 환각과 빈 출력이 되는 발화 수를 같은 생성에서 함께 잰다(docs/model-v2-eval.md §6).
  - --fallback: 같은 말을 끝없이 반복한 출력(토큰 압축률 > 2.4)만 온도를 올려 다시 푼다. WhisperKit 의 압축률 폴백과 같다.

실행(학습 서버): docs/model-v2-eval.md §7
출력: results_v2/eval/<run_name>/{results.json, summary.md, rows/<모델>/<시험셋>__<조건>.jsonl}
  rows/ 는 발화 단위 파생물이다. AI Hub 시험셋(T3a·T3b·T4)이 들어간 실행은 커밋·반출 금지.
"""

import argparse
import datetime
import functools
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
import zlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import librosa

import v2_metrics as M
from t2_audit import format_audit
from diagnose_farfield_baseline import GreedyDecoder, build_augmentor, degrade, mix_babble

# 서버 CUDA/cuDNN 불일치 우회 — 서버에서 재확인 전에는 켜지 않는다(CLAUDE.md, docs/model-v2-env.md §6).
torch.backends.cudnn.enabled = False

SR = 16000
ROOT = Path(__file__).resolve().parent

# ────────────────────────────────────────────
# 1. 모델·시험셋 등록부
# ────────────────────────────────────────────
MODEL_REGISTRY = {
    "current": {
        "kind": "whisper", "path": "best_model_vocab_e/best", "local": True,
        "desc": "현행 배포 모델 (whisper-base 전체 미세조정, 런 E)",
    },
    "whisper-base": {
        "kind": "whisper", "path": "openai/whisper-base",
        "desc": "원본 (참고용, 정서법 출력)",
    },
    "whisper-small": {
        "kind": "whisper", "path": "openai/whisper-small",
        "desc": "원본 (참고용, 정서법 출력, v2 출발점)",
    },
    "slplab-l2": {
        "kind": "ctc", "token_map": "jamo",
        "path": "slplab/wav2vec2-XLSR-300m_KoreanPhonene_spoken_by_foreigners",
        "revision": "8c340790793e9b09f53882c2451bc5cef3764db2",
        "desc": "공개 학습자 음소 모델 (XLS-R 300M CTC, AI Hub 71469 학습, 라이선스 표기 없음)",
    },
    "slplab-mfa": {
        "kind": "ctc", "token_map": "mfa",
        "path": "slplab/wav2vec2-xls-r-300m_phone-mfa_korean",
        "revision": "e26ff9dfb62169acf445d0060ef56863c018b20e",
        "desc": "공개 원어민 음소 모델 (XLS-R 300M CTC, Apache-2.0, 음소 기호→자모 매핑은 추정)",
    },
}
DEFAULT_MODELS = "current,whisper-base,whisper-small,slplab-l2,slplab-mfa"

TESTSET_INFO = {
    "T1": "Zeroth test, 깨끗한 낭독 (정답 = G2P)",
    "T2": "합성 오발음 + 무의미 음절 (정답 = 심은 글자열)",
    "T3a": "AI Hub 608 청각장애 발화, 사람 2명 들린 대로 전사",
    "T3b": "AI Hub 71434 공식 Test (안심존 안에서만)",
    "T4": "AI Hub 71469 Validation (음소열 전사)",
}
OUTPUT_LABEL = {"syllable": "한글 음절열", "jamo": "위치 없는 자모"}


def _split(s):
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def _floats(s):
    return [float(x) for x in _split(s)]


def _finite(x):
    return float(x) if x is not None and math.isfinite(x) else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ────────────────────────────────────────────
# 2. 매니페스트
# ────────────────────────────────────────────
def _resolve_wav(wav, base_dir):
    wav = os.path.expanduser(wav)
    if not os.path.isabs(wav):
        wav = str((Path(base_dir) / wav).resolve())
    return wav


def load_manifest(path, num_samples=0, max_sec=30.0):
    """라벨 규약 v2 JSONL → 평가 레코드. 필수 필드: wav_path, label."""
    path = Path(path)
    recs, skipped, seen = [], Counter(), set()
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped["JSON 오류"] += 1
                continue
            wav = obj.get("wav_path") or ""
            label = " ".join((obj.get("label") or "").split())
            if not wav or not label:
                skipped["wav_path·label 없음"] += 1
                continue
            wav = _resolve_wav(wav, path.parent)
            if not os.path.exists(wav):
                skipped["wav 없음"] += 1
                continue
            dur = obj.get("duration")
            if dur is not None and float(dur) > max_sec:
                skipped[f"{max_sec:g}초 초과"] += 1
                continue
            if not M.hangul_syllables(label):
                skipped["label 에 한글 음절 없음"] += 1
                continue
            rid = str(obj.get("id") or f"{path.stem}:{ln}")
            if rid in seen:
                raise ValueError(f"{path}: id 중복 {rid!r}")
            seen.add(rid)
            recs.append({
                "id": rid, "wav_path": wav, "label": label,
                "canonical": " ".join((obj.get("canonical") or "").split()) or None,
                "label_type": obj.get("label_type"), "source": obj.get("source"),
                "speaker_id": obj.get("speaker_id"),
            })
            if num_samples and len(recs) >= num_samples:
                break
    return recs, dict(skipped)


def discover_testsets(args):
    noisy = set(_split(args.noisy_testsets))
    infos, records = {}, {}
    for tid in _split(args.testsets):
        path = Path(args.testset_dir) / f"{tid}.jsonl"
        info = {"id": tid, "desc": TESTSET_INFO.get(tid, ""), "path": str(path),
                "noisy": tid in noisy}
        infos[tid] = info
        if not path.exists():
            info.update(status="건너뜀", reason=f"매니페스트 없음 ({path})")
            continue
        try:
            recs, skipped = load_manifest(path, args.num_samples, args.max_sec)
        except Exception as e:                                    # noqa: BLE001
            info.update(status="실패", reason=f"매니페스트 읽기 실패: {e}")
            continue
        if not recs:
            info.update(status="실패", reason=f"유효 발화 0개 (제외: {skipped})")
            continue
        meta_path = path.with_suffix(".meta.json")
        if meta_path.exists():
            try:
                info["meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:                                     # noqa: BLE001
                info["meta"] = "읽기 실패"
        info.update(
            status="평가", n=len(recs), skipped=skipped,
            n_with_canonical=sum(1 for r in recs if r["canonical"]),
            n_canonical_ne_label=sum(1 for r in recs if r["canonical"] and r["canonical"] != r["label"]),
            label_types=dict(Counter(r["label_type"] or "미기재" for r in recs)),
        )
        records[tid] = recs
    return infos, records


def conditions_for(info, args):
    conds = [{"name": "clean"}]
    if info["noisy"]:
        conds += [{"name": f"noise_snr{s:g}", "noise_snr": s} for s in _floats(args.noise_snr_list)]
        conds += [{"name": f"babble_snr{s:g}", "babble_snr": s} for s in _floats(args.babble_snr_list)]
    return conds


def load_pool(path, max_sec):
    """babble 간섭 화자 풀(held-out, Zeroth test) — wav 경로 목록."""
    path = Path(path)
    pool = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            wav = obj.get("wav_path")
            if not wav:
                continue
            wav = _resolve_wav(wav, path.parent)
            dur = obj.get("duration")
            if os.path.exists(wav) and (dur is None or float(dur) <= max_sec):
                pool.append(os.path.realpath(wav))
    return pool


# ────────────────────────────────────────────
# 3. 오디오 (조건별 결정적 혼합)
# ────────────────────────────────────────────
@functools.lru_cache(maxsize=1024)
def load_wav(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)


def utt_seed(*parts):
    """프로세스와 무관한 고정 시드 (파이썬 hash() 는 실행마다 바뀌어 쓰지 않는다)."""
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8"))


def make_audio(rec, cond, tid, ctx):
    a = load_wav(rec["wav_path"])
    if len(a) > ctx.max_sec * SR:
        raise ValueError(f"{ctx.max_sec:g}초 초과 ({len(a) / SR:.1f}초)")
    if cond["name"] == "clean":
        return a
    seed = utt_seed(ctx.seed, tid, cond["name"], rec["id"])
    random.seed(seed)
    np.random.seed(seed)
    if "noise_snr" in cond:
        return degrade(ctx.aug, a, reverb=False, snr_db=cond["noise_snr"])
    if "babble_snr" in cond:
        me = os.path.realpath(rec["wav_path"])
        cands = [p for p in ctx.pool if p != me]
        srcs = [load_wav(p) for p in random.Random(seed).sample(cands, ctx.babble_k)]
        return mix_babble(a, srcs, snr_db=cond["babble_snr"])
    raise ValueError(f"알 수 없는 조건 {cond}")


def precheck(cond, ctx):
    """조건을 돌릴 수 없으면 이유 문자열. (소음 파일이 없을 때 깨끗한 음성으로 몰래 대체되는 것을 막는다)"""
    if "noise_snr" in cond and not ctx.aug.noise_files:
        return f"MUSAN noise 파일 없음 ({ctx.noise_root}) — MUSAN_NOISE_DIR 또는 --noise_root 지정"
    if "babble_snr" in cond and len(ctx.pool) < ctx.babble_k + 1:
        return f"babble 간섭 풀 부족 ({ctx.pool_path}: {len(ctx.pool)}개, 필요 {ctx.babble_k + 1}개 이상)"
    return None


# ────────────────────────────────────────────
# 4. 모델 어댑터
# ────────────────────────────────────────────
def _check_local_weights(path):
    """로컬 모델 폴더의 가중치가 Git LFS 포인터인지 확인 (서버 worktree 는 LFS 를 받지 않는다)."""
    for fn in ("model.safetensors", "pytorch_model.bin"):
        p = Path(path) / fn
        if p.exists() and p.stat().st_size < 2048:
            if p.read_bytes()[:40].startswith(b"version https://git-lfs"):
                raise RuntimeError(f"{p} 가 Git LFS 포인터다 — 가중치가 있는 폴더를 --model_path 로 "
                                   f"지정하거나 그 폴더에서 git lfs pull")


def _weights_sha256(path):
    for fn in ("model.safetensors", "pytorch_model.bin"):
        p = Path(path) / fn
        if p.exists():
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
            return f"{fn}:{h.hexdigest()[:16]}"
    return None


class WhisperAdapter:
    """음절열 출력. 앱 일치 디코딩(diagnose_farfield_baseline.GreedyDecoder, neutral)."""
    output = "syllable"

    def __init__(self, spec, device):
        path = spec["path"]
        if os.path.isdir(path):
            _check_local_weights(path)
        elif spec.get("local"):
            raise FileNotFoundError(f"모델 폴더 없음: {path} (--model_path 로 지정)")
        self.dec = GreedyDecoder(path, device=device, neutral=True, allow_eot=False)
        self.fallback = spec.get("fallback")                     # None 또는 {"threshold", "temperatures", "top_k", "seed"}
        gcfg = self.dec.model.generation_config
        self.info = {
            "commit_hash": getattr(self.dec.model.config, "_commit_hash", None),
            "weights": _weights_sha256(path) if os.path.isdir(path) else None,
            "n_params": int(sum(p.numel() for p in self.dec.model.parameters())),
            "decoding": {
                "num_beams": 1, "do_sample": False, "max_new_tokens": 256,
                "language": "ko", "task": "transcribe",
                "repetition_penalty": gcfg.repetition_penalty,
                "no_repeat_ngram_size": gcfg.no_repeat_ngram_size,
                "begin_suppress_tokens": list(getattr(gcfg, "begin_suppress_tokens", None) or []),
                "fallback": self.fallback,
            },
        }

    def __call__(self, audio):
        fb = self.fallback
        if not fb:
            text, lp = self.dec.transcribe(audio)
            return {"text": text, "avg_logprob": _finite(lp), **self.dec.first_step}

        def decode(temp):
            text, lp = self.dec.transcribe(audio, temperature=temp, top_k=fb["top_k"])
            return {"text": text, "avg_logprob": _finite(lp), "tokens": self.dec.tokens}

        # 시드를 오디오로 정한다 → 실행 순서·--resume 와 무관하게 같은 발화는 같은 결과
        torch.manual_seed(utt_seed(fb["seed"], "fallback", zlib.crc32(np.ascontiguousarray(audio).tobytes())))
        out, first, tries, ratio = M.decode_with_fallback(decode, fb["threshold"], fb["temperatures"])
        res = {"text": out["text"], "avg_logprob": out["avg_logprob"], **self.dec.first_step,
               "fallback_tries": tries}
        if tries:
            res.update(hyp_greedy=first["text"], fallback_ratio=round(ratio, 3))
            if not res["first_eot"]:
                res["avg_logprob_eot"] = out["avg_logprob"]
        return res


class CTCAdapter:
    """wav2vec2 CTC 음소 모델 — greedy(프레임 argmax → 반복 축약 → blank 제거) 후 호환 자모로 매핑."""
    output = "jamo"

    def __init__(self, spec, device):
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        path, rev = spec["path"], spec.get("revision")
        self.device = device
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(path, revision=rev)
        self.model = Wav2Vec2ForCTC.from_pretrained(path, revision=rev).to(device).eval()
        if os.path.isdir(path):
            vocab_file = os.path.join(path, "vocab.json")
        else:
            from huggingface_hub import hf_hub_download
            vocab_file = hf_hub_download(path, "vocab.json", revision=rev)
        with open(vocab_file, encoding="utf-8") as f:
            vocab = json.load(f)
        self.id2tok = {int(v): k for k, v in vocab.items()}
        self.blank = self.model.config.pad_token_id
        self.mapper = M.TOKEN_MAPPERS[spec["token_map"]]
        self.info = {
            "commit_hash": getattr(self.model.config, "_commit_hash", None),
            "n_params": int(sum(p.numel() for p in self.model.parameters())),
            "vocab_size": len(vocab), "blank_id": self.blank,
            "token_map": spec["token_map"],
        }

    @torch.no_grad()
    def __call__(self, audio):
        inp = self.fe(audio, sampling_rate=SR, return_tensors="pt")
        kw = {}
        if "attention_mask" in inp:
            kw["attention_mask"] = inp["attention_mask"].to(self.device)
        logits = self.model(inp["input_values"].to(self.device), **kw).logits[0]
        raw, prev = [], None
        for i in logits.argmax(dim=-1).tolist():
            if i != prev and i != self.blank:
                raw.append(self.id2tok.get(i, f"<id{i}>"))
            prev = i
        jamo, unmapped = self.mapper(raw)
        return {"text": " ".join(raw), "jamo": jamo, "unmapped": unmapped}


class WhisperCTCHeadAdapter:
    """model-v2 하이브리드 체크포인트의 CTC 자모 헤드 출력 (whisper_ctc.py).

    greedy CTC(프레임 argmax → 반복 축약 → blank 제거) 토큰은 L2 토큰과 같은 어휘라, 음절로 되돌려
    음절 출력 모델과 똑같이 채점한다. 짝이 맞지 않는 토큰은 낱자모로 남아 '버린 출력'에 잡힌다.
    확신도(avgLogProb)는 없다 — 앱 게이트 대조는 디코더 출력(같은 체크포인트의 Whisper 어댑터)으로 한다.
    """
    output = "syllable"

    def __init__(self, spec, device):
        import whisper_ctc as W
        from transformers import WhisperFeatureExtractor
        path = spec["path"]
        if not os.path.isdir(path):
            raise FileNotFoundError(f"모델 폴더 없음: {path}")
        _check_local_weights(path)
        self.device = device
        self.fe = WhisperFeatureExtractor.from_pretrained(path)
        model, meta = W.load_hybrid(path)
        if meta is None:
            raise FileNotFoundError(f"{path} 에 {W.HEAD_WEIGHTS} 가 없다 (하이브리드 체크포인트가 아님)")
        self.model = model.to(device).eval()
        self.info = {
            "weights": _weights_sha256(path),
            "n_params": int(sum(p.numel() for p in self.model.model.encoder.parameters())
                            + sum(p.numel() for p in self.model.ctc_head.parameters())),
            "decoding": {"ctc": "greedy", "vocab_signature": meta.get("vocab_signature"),
                         "ctc_weight": meta.get("ctc_weight"), "stage": meta.get("stage")},
        }

    @torch.no_grad()
    def __call__(self, audio):
        feats = self.fe(audio, sampling_rate=SR, return_tensors="pt").input_features.to(self.device)
        text, _toks, _stray, _n = self.model.ctc_greedy(feats, len(audio))
        return {"text": text, "avg_logprob": None}


FALLBACK_KEYS = ("fallback_tries", "hyp_greedy", "fallback_ratio")
ADAPTERS = {"whisper": WhisperAdapter, "ctc": CTCAdapter, "whisper_ctc": WhisperCTCHeadAdapter}
OUTPUT_KIND = {"whisper": "syllable", "ctc": "jamo", "whisper_ctc": "syllable"}
CTC_HEAD_PREFIX = "ctc:"


def load_adapter(spec, device):
    return ADAPTERS[spec["kind"]](spec, device)


def resolve_models(args):
    overrides = {}
    for item in args.model_path or []:
        if "=" not in item:
            raise SystemExit(f"--model_path 형식은 이름=경로: {item!r}")
        k, v = item.split("=", 1)
        overrides[k.strip()] = os.path.expanduser(v.strip())
    specs = {}
    for name in _split(args.models):
        if name in MODEL_REGISTRY:
            spec = dict(MODEL_REGISTRY[name])
        elif name in overrides:
            spec = {"kind": "whisper", "local": True, "desc": "추가 Whisper 모델 (--model_path)"}
        else:
            raise SystemExit(f"모르는 모델 {name!r}. 등록: {', '.join(MODEL_REGISTRY)}. "
                             f"새 Whisper 체크포인트는 --models 에 이름을 넣고 --model_path {name}=경로")
        if name in overrides:
            path = overrides[name]
            if path.startswith(CTC_HEAD_PREFIX):            # 하이브리드 체크포인트의 CTC 헤드 출력
                path = os.path.expanduser(path[len(CTC_HEAD_PREFIX):])
                spec = {"kind": "whisper_ctc", "desc": "model-v2 CTC 자모 헤드 출력 (greedy)"}
            spec["path"] = path
            spec["revision"] = None
            spec["local"] = True
        specs[name] = spec
    for k in overrides:
        if k not in specs:
            print(f"  ⚠️ --model_path {k}=… 는 --models 에 없어 쓰지 않는다")
    return specs


# ────────────────────────────────────────────
# 5. 채점·집계
# ────────────────────────────────────────────
def score(rec, out, kind, merge):
    ref = rec["label"]
    row = {"id": rec["id"], "ref": ref, "hyp": out["text"]}
    ref_l1 = M.l1_tokens(ref, merge)
    if kind == "syllable":
        hyp = out["text"]
        hyp_l1 = M.l1_tokens(hyp, merge)
        rs, hs = M.hangul_syllables(ref), M.hangul_syllables(hyp)
        r2, h2 = M.l2_tokens(ref), M.l2_tokens(hyp)
        row.update(avg_logprob=out["avg_logprob"], nonhangul=M.count_nonhangul(hyp),
                   cer_e=M.edit_distance(rs, hs), cer_n=len(rs),
                   l2_e=M.edit_distance(r2, h2), l2_n=len(r2))
        row.update({k: out[k] for k in ("first_eot", "p_eot") + FALLBACK_KEYS if k in out})
    else:
        hyp_l1 = M.l1_from_jamo(out["jamo"], merge)
        row["unmapped"] = out["unmapped"]
    row.update(ref_l1="".join(ref_l1), hyp_l1="".join(hyp_l1),
               l1_e=M.edit_distance(ref_l1, hyp_l1), l1_n=len(ref_l1))
    can = rec.get("canonical")
    if can:
        c1 = M.l1_tokens(can, merge)
        if c1 != ref_l1:
            row["sites_l1"] = M.classify_sites(c1, ref_l1, hyp_l1)
        if kind == "syllable":
            c2 = M.l2_tokens(can)
            if c2 != r2:
                row["sites_l2"] = M.classify_sites(c2, r2, h2)
    return row


def aggregate(rows, kind):
    ok = [r for r in rows if "error" not in r]
    agg = {"n": len(ok), "errors": len(rows) - len(ok)}
    if len(ok) < len(rows):
        agg["first_error"] = next(r["error"] for r in rows if "error" in r)

    def micro(e, n):
        tn = sum(r[n] for r in ok)
        return sum(r[e] for r in ok) / tn if tn else None

    def macro(e, n):
        return _mean([r[e] / r[n] for r in ok if r[n]])

    agg["jer_l1"], agg["jer_l1_macro"] = micro("l1_e", "l1_n"), macro("l1_e", "l1_n")
    agg["empty_rate"] = (sum(1 for r in ok if not r["hyp_l1"]) / len(ok)) if ok else None
    agg["sites_l1"] = M.site_counts([r.get("sites_l1", []) for r in ok])
    if kind == "syllable":
        agg["cer"], agg["cer_macro"] = micro("cer_e", "cer_n"), macro("cer_e", "cer_n")
        agg["jer_l2"], agg["jer_l2_macro"] = micro("l2_e", "l2_n"), macro("l2_e", "l2_n")
        tn = sum(r["cer_n"] for r in ok)
        agg["nonhangul_per_ref_syllable"] = sum(r["nonhangul"] for r in ok) / tn if tn else None
        agg["avg_logprob"] = _mean([r.get("avg_logprob") for r in ok])
        agg["sites_l2"] = M.site_counts([r.get("sites_l2", []) for r in ok])
        # 첫 토큰 종료(EOT)를 허용하면(= 앱) 빈 출력이 되는 발화. 판정이 없는 옛 rows·CTC 헤드는 None
        judged = bool(ok) and all(r.get("first_eot") is not None for r in ok)
        agg["eot_empty"] = sum(1 for r in ok if r["first_eot"] and r["hyp_l1"]) if judged else None
        agg["p_eot_max"] = max(r["p_eot"] for r in ok) if judged else None
        # 폴백(--fallback)으로 다시 푼 발화와, 끝까지 압축률이 기준을 넘은 발화. 폴백 없이 잰 rows 는 None
        with_fb = bool(ok) and all("fallback_tries" in r for r in ok)
        agg["fallback_n"] = sum(1 for r in ok if r["fallback_tries"]) if with_fb else None
        agg["fallback_left"] = sum(1 for r in ok if r.get("fallback_ratio", 0) > M.FALLBACK["threshold"]) \
            if with_fb else None
    else:
        agg["unmapped_tokens"] = sum(len(r["unmapped"]) for r in ok)
        tn = sum(r["l1_n"] for r in ok)
        agg["unmapped_per_ref_token"] = agg["unmapped_tokens"] / tn if tn else None
    return agg


def top_errors(rows, top):
    subs, dels, inss, n_ref = Counter(), Counter(), Counter(), 0
    for r in rows:
        if "error" in r:
            continue
        s, d, i = M.error_counts(list(r["ref_l1"]), list(r["hyp_l1"]))
        subs.update(f"{a}→{b}" for a, b in s)
        dels.update(d)
        inss.update(i)
        n_ref += len(r["ref_l1"])
    return {"ref_tokens": n_ref, "sub": subs.most_common(top),
            "del": dels.most_common(top), "ins": inss.most_common(top)}


def run_noise_only(adapter, ctx):
    """순수 소음(음성 없음) 입력 → 환각. 참조는 빈 문자열. 클립 k 마다 시드 고정."""
    from augment import _match_length
    rows, length = [], int(ctx.noise_only_sec * SR)
    for k in range(ctx.noise_only_clips):
        seed = utt_seed(ctx.seed, "noise_only", k)
        random.seed(seed)
        np.random.seed(seed)
        path = random.choice(ctx.aug.noise_files)
        noise = _match_length(load_wav(path), length)
        noise = (0.3 * noise / (float(np.max(np.abs(noise))) + 1e-8)).astype(np.float32)
        out = adapter(noise)
        if adapter.output == "syllable":
            n_out, lp = len("".join(out["text"].split())), out["avg_logprob"]
        else:
            n_out, lp = len(out["jamo"]), None
        rows.append({"clip": k, "noise_file": os.path.basename(path), "hyp": out["text"],
                     "n_out": n_out, "avg_logprob": lp,
                     **{x: out[x] for x in ("first_eot", "p_eot", "avg_logprob_eot") + FALLBACK_KEYS if x in out}})
    return rows


def aggregate_noise_only(rows, kind, floor):
    """환각 정의·앱 노출은 v2_metrics.noise_only_stats (단위 테스트 있음).
    바깥 값 = 첫 토큰 종료 금지(옛 기준), eot_allowed = 종료 허용(앱 설정). 판정이 없으면 eot_allowed 는 없다."""
    out = M.noise_only_stats(rows, kind, floor)
    allowed = M.allow_first_eot(rows)
    if allowed is not None:
        out["eot_allowed"] = M.noise_only_stats(allowed, kind, floor)
        out["p_eot_min"] = min(r["p_eot"] for r in rows)
    return out


# ────────────────────────────────────────────
# 6. 저장·재개·재실행 비교
# ────────────────────────────────────────────
def rows_file(out_dir, model, tid, cname):
    return Path(out_dir) / "rows" / model / f"{tid}__{cname}.jsonl"


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)                       # 끝까지 쓴 파일만 남긴다 (--resume 이 믿을 수 있게)


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_results(out_dir, res):
    p = Path(out_dir) / "results.json"
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(p)
    write_summary(Path(out_dir) / "summary.md", res)


def diff_runs(a, b):
    """두 실행 폴더의 발화 단위 출력을 비교한다 (공통 파일·공통 ID 만). 같으면 종료 코드 0."""
    a, b = Path(a), Path(b)
    missing = [str(p) for p in (a, b) if not (p / "rows").is_dir()]
    if missing:
        print(f"❌ 실행 폴더가 아니다(rows/ 없음): {', '.join(missing)} — 경로·--run_name 을 확인")
        return 2
    fa = {p.relative_to(a / "rows") for p in (a / "rows").rglob("*.jsonl")}
    fb = {p.relative_to(b / "rows") for p in (b / "rows").rglob("*.jsonl")}
    common = sorted(fa & fb)
    n_utt, mismatches, max_lp = 0, [], 0.0
    for rel in common:
        def key(r):
            return r["id"] if "id" in r else f"clip{r.get('clip')}"
        ra = {key(r): r for r in read_rows(a / "rows" / rel)}
        rb = {key(r): r for r in read_rows(b / "rows" / rel)}
        for k in sorted(ra.keys() & rb.keys()):
            n_utt += 1
            x, y = ra[k], rb[k]
            if x.get("hyp") != y.get("hyp") or x.get("error") != y.get("error"):
                mismatches.append((str(rel), k, x.get("hyp"), y.get("hyp")))
            lx, ly = x.get("avg_logprob"), y.get("avg_logprob")
            if lx is not None and ly is not None:
                max_lp = max(max_lp, abs(lx - ly))
    print(f"비교: {a}  vs  {b}")
    print(f"  공통 파일 {len(common)}개 (A에만 {len(fa - fb)}, B에만 {len(fb - fa)}) · 공통 발화 {n_utt}개")
    print(f"  출력이 다른 발화: {len(mismatches)}개 · avgLogProb 최대 차이 {max_lp:.2e}")
    for m in mismatches[:10]:
        print(f"    {m[0]} [{m[1]}]\n      A: {m[2]}\n      B: {m[3]}")
    ok = bool(common) and n_utt > 0 and not mismatches
    print("  ✅ 같음" if ok else "  ❌ 다름 (또는 비교할 공통 발화 없음)")
    return 0 if ok else 1


# ────────────────────────────────────────────
# 7. 요약 markdown
# ────────────────────────────────────────────
def _f(x, pct=False):
    if x is None:
        return "—"
    return f"{x * 100:.1f}%" if pct else f"{x:.3f}"


def _cell(evals, model, tid, cname, key, pct=False):
    e = evals.get(model, {}).get(tid, {}).get(cname)
    if e is None:
        return "—"
    if e.get("status") == "실패":
        return "실패"
    return _f(e.get(key), pct)


def write_summary(path, res):
    run, models, tsets, evals = res["run"], res["models"], res["testsets"], res["evals"]
    mnames = list(models)
    syl = [m for m in mnames if models[m].get("output") == "syllable"]
    L = [f"# v2 평가 결과 — {run['run_name']}\n"]
    L.append(f"- 실행: {run['started']} ~ {run.get('finished') or '(진행 중)'}"
             + (f" · {run['elapsed_min']:.0f}분" if run.get("elapsed_min") else ""))
    for p in run.get("previous", []):
        L.append(f"- 이전 실행(`--resume` 으로 이어 받음, 끝난 조건은 그때의 `rows/` 를 다시 집계): "
                 f"{p.get('started')} ~ {p.get('finished') or '(중단)'} · 코드 `{p.get('git_commit')}`")
    env = run.get("env", {})
    dirty = env.get("git_dirty_files") or []
    dirty_note = ""
    if env.get("git_dirty"):
        dirty_note = (" (커밋 안 된 변경: " + ", ".join(f"`{d}`" for d in dirty) + ")") if dirty \
            else " (커밋 안 된 변경 있음)"
    L.append(f"- 코드: `{env.get('git_commit')}`" + dirty_note
             + f" · {env.get('gpu', env.get('device'))} · torch {env.get('torch')} · "
               f"transformers {env.get('transformers')}")
    L.append(f"- 명령: `{run['command']}`")
    L.append(f"- 시드 {run['seed']}. 소음·babble 오디오는 (시드, 시험셋, 조건, 발화 ID)로 고정된다. "
             f"재실행 비교: `python eval_v2.py --diff_runs <폴더A> <폴더B>`")
    L.append(f"- 소음: MUSAN noise `{run['noise_root']}` ({run['noise_files']}개 파일). "
             f"babble: `{run['pool_path']}` 의 발화 {run['babble_speakers']}개 등파워 합산 "
             f"(풀 {run['pool_size']}개)")
    fb = run.get("fallback")
    L.append("- 디코딩: greedy" + (
        f" + 압축률 폴백(토큰 압축률 > {fb['threshold']} 이면 온도 {fb['temperatures'][0]}~{fb['temperatures'][-1]}, "
        f"top-k {fb['top_k']} 로 다시 푼다. 앱에서 폴백을 켰을 때의 값)" if fb else " (폴백 없음)"))
    L.append(f"- L1 모음 병합: `{run['l1_merge'] or '(없음)'}` · 앱 confidenceFloor {run['confidence_floor']}")
    L.append("- 발화 단위 출력은 `rows/`. AI Hub 시험셋이 들어간 실행이면 커밋·반출 금지.\n")

    L.append("## 모델\n")
    L.append("| 이름 | 출처 | 리비전 | 출력 | 상태 |")
    L.append("|---|---|---|---|---|")
    for m in mnames:
        x = models[m]
        rev = x.get("revision") or x.get("commit_hash")
        rev = str(rev)[:16] if rev else (x.get("weights") or "—")   # 로컬 가중치는 "파일:sha256 16자" 그대로
        st = x.get("status", "")
        if x.get("reason"):
            st += f": {x['reason']}"
        L.append(f"| {m} | `{x['path']}` | `{rev}` | {OUTPUT_LABEL.get(x.get('output'), '?')} | {st} |")

    L.append("\n## 시험셋\n")
    L.append("| ID | 내용 | 상태 | 발화 | 기대≠정답 발화 | 소음 조건 |")
    L.append("|---|---|---|---:|---:|---|")
    for tid, t in tsets.items():
        st = t["status"] + (f": {t['reason']}" if t.get("reason") else "")
        L.append(f"| {tid} | {t['desc']} | {st} | {t.get('n', '—')} | "
                 f"{t.get('n_canonical_ne_label', '—')} | {'예' if t['noisy'] else '아니오'} |")
    # 합성 시험셋(T2)은 인식기로 걸러 만든다(make_synth_mispron.py). 그 인식기는 자기가 은폐하거나 크게 틀린
    # 발화가 빠진 셋을 받으므로 수치가 좋게 나온다 → 표에 † 로 표시하고 비교에서 뺀다.
    filt_by = {tid: t["meta"].get("recognizer") for tid, t in tsets.items()
               if isinstance(t.get("meta"), dict) and t["meta"].get("recognizer")}
    for tid, fr in filt_by.items():
        L.append(f"\n- **{tid} 는 `{fr}` 로 합성 충실도를 걸렀다.** `{fr}` 가 교란 자리를 기대 발음으로 듣거나 "
                 f"크게 틀린 발화를 뺐으므로 `{fr}` 의 {tid} 수치(†)는 선택 편향으로 좋게 나온다. 비교에서 뺀다.")

    # 합성 시험셋의 라벨 노이즈(사람 표본 청취, t2_audit.py). 라벨과 다르게 들리는 발화에서는 완벽한
    # 모델도 기대 발음을 적어 '은폐'로 잡히므로, 이 비율이 은폐율의 바닥값이다.
    for tid, t in tsets.items():
        meta = t.get("meta") if isinstance(t.get("meta"), dict) else {}
        line = format_audit(meta.get("audit"))
        if line:
            L.append(f"\n- **{tid} {line}.** 라벨대로 들리지 않는 발화에서는 완벽한 모델도 '은폐'로 잡힌다. "
                     f"그래서 은폐율은 이 값을 바닥으로 읽는다. 모델 간 비교는 같은 노이즈를 받으므로 유지된다.")
        elif meta.get("recognizer"):
            L.append(f"\n- {tid} 는 라벨 노이즈 표본 청취 결과가 없다(`t2_audit.py apply`). 은폐율 절댓값은 바닥값 없이 읽지 않는다.")

    def mlabel(m, tid):
        return f"{m} †" if filt_by.get(tid) == m else m

    any_sites = False
    for tid, t in tsets.items():
        if t["status"] != "평가":
            continue
        conds = t.get("conditions", ["clean"])
        L.append(f"\n## {tid} — 깨끗한 발화 (clean)\n")
        L.append("| 모델 | CER | JER-L2 | JER-L1 | 빈 출력 | 버린 출력/참조 | n |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for m in mnames:
            e = evals.get(m, {}).get(tid, {}).get("clean")
            if e is None or e.get("status") == "실패":
                L.append(f"| {m} | 실패 | 실패 | 실패 | — | — | — |" if e else f"| {m} | — | — | — | — | — | — |")
                continue
            sy = models[m].get("output") == "syllable"
            dropped = e.get("nonhangul_per_ref_syllable") if sy else e.get("unmapped_per_ref_token")
            L.append(f"| {mlabel(m, tid)} | {_f(e.get('cer')) if sy else '해당 없음'} | "
                     f"{_f(e.get('jer_l2')) if sy else '해당 없음'} | {_f(e.get('jer_l1'))} | "
                     f"{_f(e.get('empty_rate'), True)} | {_f(dropped)} | {e['n']} |")
        noisy = [c for c in conds if c != "clean"]
        if noisy:
            for key, title, cols in (("jer_l1", "JER-L1 (모든 모델)", mnames),
                                     ("jer_l2", "JER-L2 (음절 출력 모델)", syl),
                                     ("cer", "CER (음절 출력 모델)", syl)):
                if not cols:
                    continue
                L.append(f"\n## T5 ({tid} + 소음) — {title}\n")
                L.append("| 조건 | " + " | ".join(cols) + " |")
                L.append("|---|" + "---:|" * len(cols))
                for c in conds:
                    L.append(f"| {c} | " + " | ".join(_cell(evals, m, tid, c, key) for m in cols) + " |")
        judged = [m for m in syl if any(evals.get(m, {}).get(tid, {}).get(c, {}).get("eot_empty") is not None
                                        for c in conds)]
        if judged:
            L.append(f"\n## {tid} — 종료 허용(앱) 때 빈 출력이 되는 발화\n")
            L.append("위 표들은 첫 토큰 종료(EOT)를 막고 잰 값이다. 앱처럼 허용하면 아래 발화만 빈 출력으로 바뀌고 "
                     "나머지 출력은 같다. 괄호는 발화 중 가장 높은 첫 토큰 종료 확률.\n")
            L.append("| 조건 | " + " | ".join(judged) + " |")
            L.append("|---|" + "---:|" * len(judged))
            for c in conds:
                es = [evals.get(m, {}).get(tid, {}).get(c, {}) for m in judged]
                L.append(f"| {c} | " + " | ".join(
                    f"{e['eot_empty']}/{e['n']} ({e['p_eot_max']:.3f})" if e.get("eot_empty") is not None else "—"
                    for e in es) + " |")
        fell = [m for m in syl if any(evals.get(m, {}).get(tid, {}).get(c, {}).get("fallback_n") is not None
                                      for c in conds)]
        if fell:
            L.append(f"\n## {tid} — 압축률 폴백으로 다시 푼 발화\n")
            L.append("나머지 출력은 폴백이 없을 때와 같다. 괄호는 끝까지 기준을 넘어 마지막 결과를 쓴 발화.\n")
            L.append("| 조건 | " + " | ".join(fell) + " |")
            L.append("|---|" + "---:|" * len(fell))
            for c in conds:
                es = [evals.get(m, {}).get(tid, {}).get(c, {}) for m in fell]
                L.append(f"| {c} | " + " | ".join(
                    f"{e['fallback_n']}/{e['n']} ({e['fallback_left']})" if e.get("fallback_n") is not None else "—"
                    for e in es) + " |")
        # 보존·은폐 (clean)
        rows_ps = []
        for m in mnames:
            e = evals.get(m, {}).get(tid, {}).get("clean")
            if not e or e.get("status") == "실패":
                continue
            for layer in ("l1", "l2"):
                s = e.get(f"sites_{layer}")
                if s and s["n_sites"]:
                    rows_ps.append(f"| {mlabel(m, tid)} | {layer.upper()} | {s['n_sites']} | {_f(s['preserved_rate'], True)} | "
                                   f"{_f(s['concealed_rate'], True)} | {_f(s['misrecognized_rate'], True)} |")
        if rows_ps:
            any_sites = True
            L.append(f"\n## {tid} — 보존·은폐 (clean)\n")
            L.append("| 모델 | 층 | 자리 | 보존율 | 은폐율 | 오인식률 |")
            L.append("|---|---|---:|---:|---:|---:|")
            L.extend(rows_ps)
    if not any_sites:
        L.append("\n## 보존·은폐\n")
        L.append("이번 실행의 시험셋에는 기대 발음과 정답이 다른 자리가 없다(T1 은 기대 발음 = 정답 = G2P). "
                 "T2·T3·T4 매니페스트에 `canonical` 이 들어오면 이 표가 채워진다.")

    no = res.get("noise_only", {})
    if no:
        L.append(f"\n## noise-only 환각과 앱 confidenceFloor ({run['confidence_floor']})\n")
        L.append(f"MUSAN 소음만 {run['noise_only_sec']:g}초 넣었을 때. **환각 = 글자를 하나라도 낸 클립**"
                 "(음절 출력은 한글·영문·숫자 1자 이상, CTC 는 자모 1개 이상. '.' 같은 구두점만 낸 클립은 제외). "
                 "마진 = floor − 환각 시 평균 avgLogProb (클수록 앱 게이트가 잘 거른다). "
                 "게이트 통과 = 환각 중 avgLogProb ≥ floor 인 비율. "
                 "**앱 노출 = 환각이면서 게이트를 통과한 클립 ÷ 전체** (앱 화면에 뜨는 비율). "
                 "구 정의 = 구두점 포함 2글자 이상(`diagnose_farfield_baseline.py`·Phase 0 와 비교용).\n")
        L.append("**종료 허용 = 앱 설정**(WhisperKit `suppressBlank=false`). 앱에서 보이는 값은 이 줄이다. "
                 "종료 금지 = 첫 토큰 종료(EOT)를 막은 옛 기준으로, 2026-12-30 이전 기록과 비교할 때만 쓴다. "
                 "'말 없음'으로 끝내려는 모델도 차선 토큰을 내므로 환각률이 부풀려진다.\n")
        L.append("| 모델 | 디코딩 | 클립 | 환각률 | 환각 시 avgLogProb | 마진 | 게이트 통과 | 앱 노출 | 구 정의 환각률 |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        tops_no = []
        for m in mnames:
            x = no.get(m)
            if x is None:
                continue
            if x.get("status") == "실패":
                L.append(f"| {m} | — | 실패: {x['reason']} | | | | | | |")
                continue
            syl_m = "margin" in x
            whisper = models.get(m, {}).get("decoding", {}).get("ctc") is None and syl_m
            variants = [("종료 금지(옛 기준)" if whisper else "—", x)]
            if x.get("eot_allowed"):
                variants.insert(0, ("**종료 허용(앱)**", x["eot_allowed"]))
            for dec, v in variants:
                L.append(f"| {m} | {dec} | {v['n']} | {_f(v['halluc_rate'], True)} | "
                         f"{_f(v.get('avg_logprob_when_halluc')) if syl_m else '해당 없음(CTC)'} | "
                         f"{_f(v.get('margin')) if syl_m else '—'} | "
                         f"{_f(v.get('gate_pass_rate'), True) if syl_m else '—'} | "
                         f"{_f(v.get('app_exposed_rate'), True) if syl_m else '—'} | "
                         f"{_f(v.get('halluc_rate_legacy'), True)} |")
                if v.get("top_outputs"):
                    shown = " · ".join(f"`{(h[:20] + '…') if len(h) > 20 else h}` {c}" if h else f"(빈 출력) {c}"
                                       for h, c in v["top_outputs"])
                    tops_no.append(f"- **{m}**{'' if dec == '—' else ' ' + dec.strip('*')}: {shown}")
        if tops_no:
            L.append("\n자주 나온 출력 (클립 수):\n")
            L.extend(tops_no)

    fails = res.get("failures", [])
    L.append("\n## 실패·건너뜀\n")
    skipped = [f"- {tid}: {t['status']} — {t['reason']}" for tid, t in tsets.items() if t.get("reason")]
    L.extend(skipped + [f"- {f['where']}: {f['reason']}" for f in fails])
    if not skipped and not fails:
        L.append("- 없음")

    tops = res.get("top_errors", {})
    if tops:
        L.append("\n## L1 오류 상위 (clean) — 매핑·정규화 점검용\n")
        L.append("체계적으로 한쪽으로 쏠린 대치(예: 특정 모음이 늘 다른 모음으로)가 보이면 매핑이나 병합 규칙을 먼저 의심한다.\n")
        for m, per in tops.items():
            for tid, t in per.items():
                fmt = lambda xs: ", ".join(f"{k} {v}" for k, v in xs) or "—"   # noqa: E731
                L.append(f"- **{m}** / {tid} (참조 {t['ref_tokens']}토큰): 대치 {fmt(t['sub'])} · "
                         f"삭제 {fmt(t['del'])} · 삽입 {fmt(t['ins'])}")

    L.append("\n## 지표 읽는 법\n")
    L.extend([
        "- 오류율은 말뭉치 단위(전체 편집 거리 ÷ 전체 참조 길이)다. 발화 평균은 `results.json` 의 `*_macro`.",
        "- 정규화: 출력과 정답 모두 한글 음절만 남긴다(공백·구두점·숫자·영문 제거). Whisper 원본은 정서법·숫자로 "
        "적으므로 G2P 정답 대비 오류가 크게 나온다 — 참고용이다. '버린 출력/참조' 열은 음절 출력 모델이면 "
        "버린 비한글 문자 수 ÷ 참조 음절 수, CTC 모델이면 자모로 매핑하지 못한 토큰 수 ÷ 참조 L1 토큰 수다.",
        "- **CER**: 한글 음절 단위. 음절열을 내는 모델만.",
        "- **JER-L2 (초·중·종 구분)**: 음절을 초성·중성·종성 자모로 나눈 열(초성 ㅇ 포함, 종성은 초성과 다른 토큰). "
        "음절열을 내는 모델만. `diagnose_farfield_baseline.py` 의 JER 은 초성·종성을 구분하지 않으므로 값이 다르다.",
        "- **JER-L1 (위치 없는 자모)**: 초성 ㅇ 을 빼고 초성·종성을 구분하지 않으며 겹받침을 두 자음으로 푼 열. "
        "위치 없는 자모를 내는 공개 음소 모델과 비교하기 위한 공통 기준이다. "
        "**이 기준에서는 '먹어'와 '머거'가 같아진다** — 연음·끊어 읽기 차이는 L1 에 나타나지 않으므로 "
        "음절 출력 모델은 L2 로 본다.",
        f"- L1 은 모델 간 모음 목록을 맞추려고 `{run['l1_merge'] or '(없음)'}` 를 합친다(앞이 대표). "
        "slplab-mfa 가 ㅐ/ㅔ, ㅒ/ㅖ, ㅙ/ㅞ/ㅚ 를 구분하지 않기 때문이다.",
        "- **보존·은폐·오인식** (계획서 §1): 기대 발음 C, 정답 R, 출력 H 를 R 축으로 정렬한다. "
        "C 와 R 이 다른 연속 구간(자리)마다 H 가 R 과 같으면 보존, C 와 같으면 은폐, 둘 다 아니면 오인식. "
        "정의 전문과 예시: `docs/model-v2-eval.md` §3.",
        "- slplab-mfa 의 음소 기호 → 자모 매핑은 추정이다(모델 카드에 표가 없다). 위 'L1 오류 상위'로 확인한다.",
        "- slplab-l2 는 AI Hub 71469 로 학습됐다. T4(71469 Validation)에서는 학습 분포와 같아 유리하다.",
    ])
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ────────────────────────────────────────────
# 8. 메인
# ────────────────────────────────────────────
def env_info(device):
    import transformers
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "librosa": librosa.__version__,
            "numpy": np.__version__, "device": device, "cudnn_enabled": torch.backends.cudnn.enabled}
    if device.startswith("cuda") and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).splitlines()
        info["git_dirty"] = bool(dirty)
        info["git_dirty_files"] = [d.strip() for d in dirty[:20]]
    except Exception:                                             # noqa: BLE001
        info["git_commit"] = None
    return info


def resolve_out_dir(args):
    root = Path(args.out_root)
    name = args.run_name or datetime.date.today().strftime("%Y%m%d")
    out = root / name
    if out.exists() and not args.resume:
        if args.run_name:
            raise SystemExit(f"{out} 가 이미 있다. 이어 하려면 --resume, 새로 하려면 다른 --run_name")
        k = 2
        while (root / f"{name}-{k}").exists():
            k += 1
        out = root / f"{name}-{k}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def parse_args():
    ap = argparse.ArgumentParser(description="model-v2 평가 (기준선·합격 판정)")
    ap.add_argument("--models", default=DEFAULT_MODELS,
                    help=f"평가할 모델 이름(콤마). 등록: {', '.join(MODEL_REGISTRY)}")
    ap.add_argument("--model_path", action="append", default=[], metavar="이름=경로",
                    help="모델 경로 지정/추가 (반복 가능). 예: current=~/…/best_model_vocab_e/best, "
                         "v2a=ckpt_v2/A/best (등록에 없는 이름은 Whisper 체크포인트로 본다), "
                         "v2a-ctc=ctc:ckpt_v2/A/best (경로 앞 'ctc:' = 같은 체크포인트의 CTC 헤드 출력)")
    ap.add_argument("--testset_dir", default="data_v2/testsets")
    ap.add_argument("--testsets", default="T1,T2,T3a,T3b,T4",
                    help="평가할 시험셋 ID(콤마). <testset_dir>/<ID>.jsonl 이 없으면 건너뜀")
    ap.add_argument("--noisy_testsets", default="T1,T3a", help="T5 소음 조건을 적용할 시험셋")
    ap.add_argument("--num_samples", type=int, default=0, help="시험셋마다 앞에서 N개 (0=전부)")
    ap.add_argument("--max_sec", type=float, default=30.0, help="이보다 긴 발화는 제외 (Whisper 창)")
    ap.add_argument("--noise_snr_list", default="0,5,10", help="MUSAN 소음 SNR(dB). 빈 값이면 생략")
    ap.add_argument("--babble_snr_list", default="0,5,10", help="babble SNR(dB). 빈 값이면 생략")
    ap.add_argument("--babble_speakers", type=int, default=5, help="babble 합산 화자(발화) 수 K")
    ap.add_argument("--interferer_jsonl", default="data_v2/testsets/T1.jsonl",
                    help="babble 간섭 풀 (held-out = Zeroth test, CLAUDE.md 절대 원칙)")
    ap.add_argument("--noise_root", default=os.environ.get("MUSAN_NOISE_DIR", "/data/musan/noise"))
    ap.add_argument("--noise_only_clips", type=int, default=50)
    ap.add_argument("--noise_only_sec", type=float, default=8.0)
    ap.add_argument("--confidence_floor", type=float,
                    default=float(os.environ.get("CONFIDENCE_FLOOR", "-0.8")),
                    help="앱 avgLogProb 게이트 (On-Voice confidenceFloor)")
    ap.add_argument("--l1_merge", default=M.DEFAULT_L1_MERGE,
                    help="L1 모음 병합 규칙 (앞이 대표). 빈 값이면 병합 없음")
    ap.add_argument("--top_errors", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out_root", default="results_v2/eval")
    ap.add_argument("--run_name", default=None, help="기본: 오늘 날짜(YYYYMMDD), 있으면 -2, -3 …")
    ap.add_argument("--fallback", action="store_true",
                    help="Whisper 출력에 앱(WhisperKit)과 같은 압축률 폴백을 적용한다 (반복 폭주 억제, docs/model-v2-eval.md §6). "
                         "앱에서 폴백을 켰을 때만 맞는 값이다")
    ap.add_argument("--resume", action="store_true", help="같은 --run_name 의 끝난 조건은 다시 돌리지 않는다")
    ap.add_argument("--diff_runs", nargs=2, metavar=("A", "B"),
                    help="두 실행 폴더의 발화 단위 출력 비교만 하고 끝낸다")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.diff_runs:
        sys.exit(diff_runs(*args.diff_runs))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    merge = M.parse_merge(args.l1_merge)
    out_dir = resolve_out_dir(args)
    specs = resolve_models(args)
    tinfo, records = discover_testsets(args)

    aug = build_augmentor(args.noise_root, None)
    aug.noise_files = sorted(aug.noise_files)        # rglob 순서에 기대지 않는다 (재현성)
    need_pool = bool(_floats(args.babble_snr_list)) and any(t["noisy"] for t in tinfo.values() if t["status"] == "평가")
    pool = []
    if need_pool and Path(args.interferer_jsonl).exists():
        pool = load_pool(args.interferer_jsonl, args.max_sec)
    ctx = SimpleNamespace(seed=args.seed, aug=aug, pool=pool, pool_path=args.interferer_jsonl,
                          babble_k=args.babble_speakers, noise_root=args.noise_root,
                          max_sec=args.max_sec, noise_only_clips=args.noise_only_clips,
                          noise_only_sec=args.noise_only_sec)
    for tid, t in tinfo.items():
        if t["status"] == "평가":
            t["conditions"] = [c["name"] for c in conditions_for(t, args)]

    prev = {}
    if args.resume and (out_dir / "results.json").exists():
        prev = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        if bool(prev.get("run", {}).get("args", {}).get("fallback")) != args.fallback:
            raise SystemExit("--resume: 이전 실행과 --fallback 이 다르다. 디코딩이 섞이므로 새 --run_name 을 쓴다")
    fallback = {**M.FALLBACK, "seed": args.seed} if args.fallback else None
    for spec in specs.values():
        if spec["kind"] == "whisper":                            # CTC 출력에는 폴백이 없다
            spec["fallback"] = fallback

    t0 = time.time()
    res = {
        "run": {
            "run_name": out_dir.name, "out_dir": str(out_dir), "command": " ".join(sys.argv),
            "started": datetime.datetime.now().isoformat(timespec="seconds"), "finished": None,
            "seed": args.seed, "args": vars(args), "env": env_info(device),
            "noise_root": args.noise_root, "noise_files": len(aug.noise_files),
            "pool_path": args.interferer_jsonl, "pool_size": len(pool),
            "babble_speakers": args.babble_speakers, "l1_merge": args.l1_merge,
            "confidence_floor": args.confidence_floor, "noise_only_sec": args.noise_only_sec,
            "fallback": fallback,
        },
        "models": {}, "testsets": tinfo, "evals": {}, "noise_only": {}, "top_errors": {},
        "failures": [],
    }
    if prev:
        pr = prev.get("run", {})
        res["run"]["previous"] = pr.get("previous", []) + [{
            "started": pr.get("started"), "finished": pr.get("finished"), "command": pr.get("command"),
            "git_commit": pr.get("env", {}).get("git_commit")}]
    save_results(out_dir, res)
    print(f"\n📁 결과: {out_dir}")
    for tid, t in tinfo.items():
        print(f"  [{tid}] {t['status']}" + (f" — {t.get('reason')}" if t.get("reason") else
                                           f" — {t['n']}개, 조건 {', '.join(t['conditions'])}"))

    for name, spec in specs.items():
        out_kind = OUTPUT_KIND[spec["kind"]]
        minfo = {"path": spec["path"], "kind": spec["kind"], "output": out_kind,
                 "revision": spec.get("revision"), "desc": spec.get("desc")}
        res["models"][name] = minfo
        res["evals"][name] = {}
        plan = []
        for tid, recs in records.items():
            for cond in conditions_for(tinfo[tid], args):
                why = precheck(cond, ctx)
                if why:
                    res["evals"][name].setdefault(tid, {})[cond["name"]] = {"status": "실패", "reason": why}
                    res["failures"].append({"where": f"{name}/{tid}/{cond['name']}", "reason": why})
                    continue
                plan.append((tid, cond))
        no_file = rows_file(out_dir, name, "_noise_only", "clips")
        no_why = None if aug.noise_files else f"MUSAN noise 파일 없음 ({args.noise_root})"
        pending = [(tid, c) for tid, c in plan
                   if not (args.resume and rows_file(out_dir, name, tid, c["name"]).exists())]
        need_no = args.noise_only_clips > 0 and not no_why and not (args.resume and no_file.exists())

        adapter = None
        if pending or need_no:
            print(f"\n{'=' * 72}\n  모델 {name}: {spec['path']}\n{'=' * 72}")
            try:
                adapter = load_adapter(spec, device)
                minfo.update(status="평가", **adapter.info)
            except Exception as e:                                # noqa: BLE001
                reason = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:300] if str(e).strip() else ''}"
                minfo.update(status="실패", reason=reason, traceback=traceback.format_exc()[-2000:])
                res["failures"].append({"where": f"{name} (모델 로드)", "reason": reason})
                for tid, cond in plan:
                    res["evals"][name].setdefault(tid, {})[cond["name"]] = {"status": "실패", "reason": "모델 로드 실패"}
                print(f"  ❌ 모델 로드 실패: {reason}")
                save_results(out_dir, res)
                continue
        else:
            old = prev.get("models", {}).get(name, {})
            minfo.update({k: v for k, v in old.items() if k not in minfo}, status=old.get("status", "평가"))

        for tid, cond in plan:
            rf = rows_file(out_dir, name, tid, cond["name"])
            t1 = time.time()
            if (tid, cond) in pending:
                rows = []
                for k, rec in enumerate(records[tid]):
                    try:
                        audio = make_audio(rec, cond, tid, ctx)
                        rows.append(score(rec, adapter(audio), out_kind, merge))
                    except Exception as e:                        # noqa: BLE001
                        rows.append({"id": rec["id"], "error": f"{type(e).__name__}: {e}"})
                    if (k + 1) % 100 == 0:
                        print(f"    … {tid}/{cond['name']} {k + 1}/{len(records[tid])}", flush=True)
                write_rows(rf, rows)
            else:
                rows = read_rows(rf)
            agg = aggregate(rows, out_kind)
            agg["sec"] = round(time.time() - t1, 1)
            if agg["n"] == 0:
                agg = {"status": "실패", "reason": f"모든 발화 실패: {agg.get('first_error')}", **agg}
                res["failures"].append({"where": f"{name}/{tid}/{cond['name']}", "reason": agg["reason"]})
            res["evals"][name].setdefault(tid, {})[cond["name"]] = agg
            if cond["name"] == "clean" and agg.get("n"):
                res["top_errors"].setdefault(name, {})[tid] = top_errors(rows, args.top_errors)
            print(f"  [{name:>13} {tid:>4} {cond['name']:>13}] n={agg.get('n')} "
                  f"CER={_f(agg.get('cer'))} JER-L2={_f(agg.get('jer_l2'))} JER-L1={_f(agg.get('jer_l1'))} "
                  f"({agg['sec']:.0f}s)", flush=True)
            save_results(out_dir, res)

        if args.noise_only_clips > 0:
            if no_why:
                res["noise_only"][name] = {"status": "실패", "reason": no_why}
                res["failures"].append({"where": f"{name}/noise-only", "reason": no_why})
            else:
                try:
                    no_rows = run_noise_only(adapter, ctx) if need_no else read_rows(no_file)
                    if need_no:
                        write_rows(no_file, no_rows)
                    res["noise_only"][name] = aggregate_noise_only(no_rows, out_kind, args.confidence_floor)
                    x = res["noise_only"][name]
                    print(f"  [{name:>13} noise-only] 환각률={_f(x['halluc_rate'], True)} "
                          f"avgLogProb={_f(x.get('avg_logprob_when_halluc'))} 마진={_f(x.get('margin'))}"
                          + (f" · 종료 허용(앱) 환각률={_f(x['eot_allowed']['halluc_rate'], True)}"
                             if x.get("eot_allowed") else ""))
                except Exception as e:                            # noqa: BLE001
                    reason = f"{type(e).__name__}: {e}"
                    res["noise_only"][name] = {"status": "실패", "reason": reason}
                    res["failures"].append({"where": f"{name}/noise-only", "reason": reason})

        if adapter is not None:
            del adapter
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        save_results(out_dir, res)

    res["run"]["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    res["run"]["elapsed_min"] = (time.time() - t0) / 60
    save_results(out_dir, res)
    print(f"\n✅ 저장: {out_dir}/results.json , summary.md")


if __name__ == "__main__":
    main()

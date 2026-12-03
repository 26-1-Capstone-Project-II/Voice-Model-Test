"""
KsponSpeech → model-v2 학습 매니페스트 (A2, 라벨 규약 v2)
==========================================================
docs/model-v2-plan.md §3.1 규칙 5: 불명확 발음 표시 `*` 가 붙은 발화는 학습에서 뺀다.
현행 prepare_kspon.py 는 `*` 기호만 지우고 발화를 남긴다. 이 스크립트는 발화를 뺀다.

- 고르는 발화: 현행 학습분과 같은 부분집합(A2 = "현행 사용분").
  prepare_kspon.py 와 같은 순서로 .trn 을 읽고, 같은 시드로 섞고, 오디오가 있는 것만 남긴 뒤
  --max_utts 로 자르고, 같은 비율(test 2%, validation 2%)로 앞을 떼어 낸 나머지(train)만 쓴다.
  그 안에서 --drop_markers 의 표시가 있는 발화를 뺀다.
- 기본 제외 표시: `*`(불명확 발음, 계획서 규칙 5)와 `u/`(알아들을 수 없는 발화). `u/` 는 계획서에
  없는 추가다. 전사가 없는 말소리가 오디오에 남아 라벨이 오디오보다 짧아지기 때문이다.
  `--drop_markers "*"` 로 계획서 규칙만 적용할 수 있다. 다른 표시(o/ 등)의 발화 수는 prep_meta.json 에 센다.
- 라벨: 이중 전사의 (발음) 쪽 → G2P. canonical = label = G2P(transcript), label_type = g2p.
  (KsponSpeech 는 정상 발화라 기대 발음 = 들린 대로로 둔다. 화자 ID 는 공개 배포본에 없다.)
- AI Hub 데이터다. 출력(wav·jsonl·prep_meta)은 커밋·반출 금지. 기본 출력 data_v2/kspon 은 gitignore 됨.

실행(서버):
  PYTHONNOUSERSITE=1 python prepare_kspon_v2.py --require_g2pk \
      --audio_root <KsponSpeech 오디오 루트> --trn <KsponSpeech_scripts/train.trn> \
      --output_dir data_v2/kspon --max_utts 60000
"""

import argparse
import datetime
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

from prepare_kspon import (MAX_SEC, MIN_SEC, TARGET_SR, load_pcm, normalize_kspon,
                           pairs_from_trn)

SOURCE = "kspon"
PREP_META = "prep_meta.json"
_TAG_RE = re.compile(r"(?<![A-Za-z])([bnlou])/")


def markers_in(raw):
    """원 전사에 들어 있는 표시 집합. '*', '+', 'b/', 'n/', 'l/', 'o/', 'u/'."""
    found = set()
    if "*" in raw:
        found.add("*")
    if "+" in raw:
        found.add("+")
    for m in _TAG_RE.finditer(raw):
        found.add(m.group(1) + "/")
    return found


def select_legacy_train(pairs, seed, max_utts, val_ratio, test_ratio):
    """prepare_kspon.py 의 선택·분할을 그대로 재현해 train 몫의 (원래 번호, pcm, 원 전사) 를 돌려준다."""
    pairs = list(pairs)
    random.Random(seed).shuffle(pairs)
    pairs = [p for p in pairs if Path(p[0]).exists()]
    if max_utts > 0:
        pairs = pairs[:max_utts]
    n = len(pairs)
    start = int(n * test_ratio) + int(n * val_ratio)
    return [(i, pcm, raw) for i, (pcm, raw) in enumerate(pairs) if i >= start], n


def main():
    ap = argparse.ArgumentParser(description="KsponSpeech → model-v2 학습 매니페스트 (A2)")
    ap.add_argument("--audio_root", required=True)
    ap.add_argument("--trn", required=True, help="KsponSpeech_scripts/train.trn")
    ap.add_argument("--output_dir", default="data_v2/kspon")
    ap.add_argument("--max_utts", type=int, default=60000, help="현행 학습과 같은 값 (run_vocab_pipeline.sh 기본 60000)")
    ap.add_argument("--val_ratio", type=float, default=0.02, help="prepare_kspon.py 와 같은 값")
    ap.add_argument("--test_ratio", type=float, default=0.02, help="prepare_kspon.py 와 같은 값")
    ap.add_argument("--seed", type=int, default=42, help="prepare_kspon.py 와 같은 값")
    ap.add_argument("--drop_markers", default="*,u/",
                    help="이 표시가 있는 발화를 뺀다(콤마). 계획서 규칙 5 만: \"*\"")
    ap.add_argument("--require_g2pk", action="store_true", help="g2pk 가 없으면 중단 (T1 과 같은 G2P)")
    args = ap.parse_args()

    from g2p_label_cache import _engine_name, build_label_map, g2p_signature
    engine = _engine_name()
    if engine != "g2pk":
        msg = f"G2P 엔진이 g2pk 가 아니다({engine}). T1 정답과 라벨 규약이 달라진다."
        if args.require_g2pk:
            sys.exit("❌ " + msg)
        print("⚠️ " + msg)

    drop = {m.strip() for m in args.drop_markers.split(",") if m.strip()}
    if "*" not in drop:
        print("⚠️ --drop_markers 에 '*' 가 없다. 계획서 §3.1 규칙 5 위반이라 train_v2.py 가 이 매니페스트를 거부한다.")

    out_dir = Path(args.output_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    pairs = pairs_from_trn(args.trn, args.audio_root)
    print(f"📂 .trn 페어 {len(pairs):,}개")
    chosen, n_selected = select_legacy_train(pairs, args.seed, args.max_utts, args.val_ratio, args.test_ratio)
    print(f"   현행 선택 {n_selected:,}개 중 train 몫 {len(chosen):,}개")

    marker_utts = Counter()
    dropped = Counter()
    keep = []
    for i, pcm, raw in chosen:
        ms = markers_in(raw)
        marker_utts.update(ms)
        hit = sorted(ms & drop)
        if hit:
            dropped["marker:" + "+".join(hit)] += 1
            continue
        text = normalize_kspon(raw)
        if len(text) < 2 or not re.search(r"[가-힣]", text):
            dropped["badtext"] += 1
            continue
        keep.append((i, pcm, text))

    print(f"🔤 G2P ({engine}) {len(keep):,}문장")
    label_map = build_label_map([t for _, _, t in keep], cache_dir=out_dir, desc="kspon_v2")

    n_written = 0
    total_sec = 0.0
    with open(out_dir / "train.jsonl", "w", encoding="utf-8") as fo:
        for i, pcm, text in tqdm(keep, desc="wav"):
            try:
                audio = load_pcm(pcm)
            except Exception:
                dropped["noaudio"] += 1
                continue
            dur = len(audio) / TARGET_SR
            if dur < MIN_SEC or dur > MAX_SEC:
                dropped["duration"] += 1
                continue
            label = (label_map.get(text) or "").strip()
            if len(label) < 2:
                dropped["nolabel"] += 1
                continue
            wav = wav_dir / f"train_{i:07d}.wav"
            if not wav.exists():
                sf.write(str(wav), audio, TARGET_SR)
            fo.write(json.dumps({
                "wav_path": str(wav.resolve()), "transcript": text, "canonical": label, "label": label,
                "label_type": "g2p", "source": SOURCE, "speaker_id": None,
                "duration": float(dur), "kspon_id": Path(pcm).stem,
            }, ensure_ascii=False) + "\n")
            n_written += 1
            total_sec += dur

    meta = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv), "args": vars(args),
        "drop_markers": sorted(drop),
        "n_trn_pairs": len(pairs), "n_selected_legacy": n_selected, "n_train_share": len(chosen),
        "n_written": n_written, "hours": round(total_sec / 3600, 2),
        "dropped": dict(dropped), "utts_with_marker": dict(marker_utts),
        "g2p_engine": engine, "g2p_signature": g2p_signature(),
        "note": "AI Hub KsponSpeech 파생물. 커밋·반출 금지.",
    }
    (out_dir / PREP_META).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n✅ {out_dir}/train.jsonl: {n_written:,}개, {meta['hours']}시간")
    print(f"   제외: {dict(dropped)}")
    print(f"   표시별 발화 수(train 몫): {dict(marker_utts)}")


if __name__ == "__main__":
    main()

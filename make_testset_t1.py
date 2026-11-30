"""
make_testset_t1.py — T1 시험셋 매니페스트 생성 (Zeroth test, 깨끗한 낭독)
=========================================================================
계획서 §2 T1, 라벨 규약 v2(§3.1). zeroth_dataset/test.jsonl → data_v2/testsets/T1.jsonl

  transcript = Zeroth 원문 (정서법)
  canonical  = label = G2P(transcript)     label_type=g2p (정상 발화라 기대 발음 = 들린 대로)
  G2P 는 학습 라벨과 같은 함수다(g2p_label_cache → korean_g2p_nomecab.load_g2p, 어절 단위).
  source=zeroth_test, speaker_id=null (Bingsu/zeroth-korean 에 화자 ID 가 없다, docs/phase0-findings.md §3)

거르는 기준은 diagnose_farfield_baseline.py 와 같다: 길이 1~25초, wav 존재, 라벨 2자 이상.
G2P 엔진과 규약 지문은 T1.meta.json 에 남는다. g2pk 가 없으면 폴백 엔진으로 만들어져
학습 라벨과 달라질 수 있으므로 경고한다(--require_g2pk 면 중단).

이 파일은 eval_v2.py 의 babble 간섭 풀(--interferer_jsonl 기본값)도 겸한다 — Zeroth test 는
학습 화자와 배타적인 held-out 풀이다(CLAUDE.md 절대 원칙).

실행(서버):
    python make_testset_t1.py --zeroth_dir ~/mingly_workspace/Voice-Model-Test/zeroth_dataset
"""

import argparse
import datetime
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="T1(Zeroth test) 매니페스트 생성")
    ap.add_argument("--zeroth_dir", default="zeroth_dataset")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="data_v2/testsets/T1.jsonl")
    ap.add_argument("--min_sec", type=float, default=1.0)
    ap.add_argument("--max_sec", type=float, default=25.0)
    ap.add_argument("--require_g2pk", action="store_true", help="g2pk 가 없으면 중단")
    args = ap.parse_args()

    zdir = Path(os.path.expanduser(args.zeroth_dir))
    src = zdir / f"{args.split}.jsonl"
    if not src.exists():
        raise SystemExit(f"{src} 없음 (prepare_zeroth.py 로 만든 zeroth_dataset 경로를 지정)")

    objs, skipped = [], Counter()
    with open(src, encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped["JSON 오류"] += 1
                continue
            dur = float(obj.get("duration") or 0)
            if dur < args.min_sec or dur > args.max_sec:
                skipped[f"길이 {args.min_sec:g}~{args.max_sec:g}초 밖"] += 1
                continue
            wav = os.path.expanduser(obj.get("wav_path") or "")
            if wav and not os.path.isabs(wav):
                wav = str((zdir / wav).resolve())
            if not wav or not os.path.exists(wav):
                skipped["wav 없음"] += 1
                continue
            text = " ".join((obj.get("transcript") or "").split())
            if not text:
                skipped["transcript 없음"] += 1
                continue
            objs.append({"wav": wav, "dur": dur, "text": text})

    from g2p_label_cache import build_label_map, g2p_signature, _engine_name
    engine = _engine_name()
    if engine != "g2pk":
        msg = "⚠️ g2pk 를 불러오지 못해 폴백 G2P 로 라벨을 만든다 — 학습 라벨과 다를 수 있다"
        if args.require_g2pk:
            raise SystemExit(msg)
        print(msg)
    label_map = build_label_map([o["text"] for o in objs], cache_dir=None, desc="T1")

    rows, ids = [], set()
    for o in objs:
        label = re.sub(r"\s+", " ", label_map.get(o["text"], "")).strip()
        if len(label) < 2:
            skipped["라벨 2자 미만"] += 1
            continue
        rid = Path(o["wav"]).stem
        if rid in ids:
            raise SystemExit(f"id 중복: {rid}")
        ids.add(rid)
        rows.append({
            "id": rid, "wav_path": o["wav"], "duration": round(o["dur"], 3),
            "transcript": o["text"], "canonical": label, "label": label,
            "label_type": "g2p", "source": "zeroth_test", "speaker_id": None,
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {
        "testset": "T1", "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_jsonl": str(src.resolve()),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest()[:16],
        "n": len(rows), "skipped": dict(skipped),
        "filter": {"min_sec": args.min_sec, "max_sec": args.max_sec},
        "g2p_engine": engine, "g2p_signature": g2p_signature(),
        "manifest_sha256": hashlib.sha256(out.read_bytes()).hexdigest()[:16],
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    print(f"✅ {out}: {len(rows)}개 (제외 {dict(skipped)}) · G2P {engine} / 규약 {meta['g2p_signature']}")


if __name__ == "__main__":
    main()

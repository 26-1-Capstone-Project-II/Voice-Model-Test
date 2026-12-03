"""
t2_audit.py — T2(합성 오발음 시험셋) 라벨 노이즈 표본 청취 (순수 파이썬)
=========================================================================
T2 전수 청취 대신 무작위 표본만 사람이 듣고, "라벨과 다르게 들리는 비율"(라벨 노이즈)을 잰다.
라벨 노이즈는 모든 모델에 똑같이 불리하게 작용한다: 오류가 안 들리는 음성에는 완벽한 모델도
기대 발음을 적어 '은폐'로 잡힌다. 그래서 모델 간 비교는 유지되지만 은폐율 절댓값은 이 비율만큼
부풀려진다 → eval_v2.py 요약에 "은폐율 바닥값"으로 함께 표시한다(docs/model-v2-synth.md §8-1).

  # 1) 청취 시트 (make_synth_mispron.py 가 T2 를 만들 때 자동으로 만든다. 기존 T2 는 직접)
  python t2_audit.py sheet --t2 data_v2/synth_mispron/<run>/T2.jsonl --n 50
  #    → <run>/t2_audit/ (음성 + t2_audit.csv). '들어 보니(O/X)' 칸을 채운다. 모르겠으면 ? 또는 빈칸
  # 2) 결과 반영 → T2.meta.json 의 "audit"
  python t2_audit.py apply --t2 data_v2/synth_mispron/<run>/T2.jsonl \
      --sheet data_v2/synth_mispron/<run>/t2_audit/t2_audit.csv
"""

import argparse
import csv
import datetime
import hashlib
import json
import math
import random
import shutil
from pathlib import Path

SHEET_COLS = ["파일", "id", "의도한 글자열(라벨)", "기대 발음", "바뀐 자리", "들어 보니(O/X)", "메모"]
OX_COL = "들어 보니(O/X)"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def meta_path(t2_path):
    return Path(t2_path).with_suffix(".meta.json")


def sample_rows(rows, n, seed=42):
    """id 순으로 정렬한 뒤 시드 고정 무작위 n 개 (n ≥ 행 수면 전부)."""
    rows = sorted(rows, key=lambda r: r["id"])
    return random.Random(f"t2_audit|{seed}").sample(rows, min(n, len(rows)))


def make_sheet(t2_path, n=50, seed=42, out_dir=None, describe=None):
    """청취 시트 폴더를 만든다. 반환: 시트 CSV 경로. describe(canonical, perturbations) → 바뀐 자리 설명."""
    t2_path = Path(t2_path)
    out_dir = Path(out_dir) if out_dir else t2_path.parent / "t2_audit"
    if (out_dir / "t2_audit.csv").exists():
        raise FileExistsError(f"{out_dir}/t2_audit.csv 가 이미 있다 — 채운 시트를 덮어쓰지 않는다")
    if describe is None:
        from mispron_synth import describe_records as describe
    out_dir.mkdir(parents=True, exist_ok=True)
    table = []
    for k, r in enumerate(sample_rows(read_jsonl(t2_path), n, seed), 1):
        name = f"{k:02d}_{r['id']}.wav"
        shutil.copyfile(r["wav_path"], out_dir / name)
        table.append({"파일": name, "id": r["id"], "의도한 글자열(라벨)": r["label"],
                      "기대 발음": r["canonical"],
                      "바뀐 자리": describe(r["canonical"], r.get("perturbations") or []),
                      OX_COL: "", "메모": ""})
    sheet = out_dir / "t2_audit.csv"
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLS)
        w.writeheader()
        w.writerows(table)
    (out_dir / "README.txt").write_text(
        "T2 라벨 노이즈 표본 청취 (t2_audit.py)\n"
        "- 먼저 음성만 듣고 바뀐 자리 주변에서 들린 것을 떠올린 뒤 '의도한 글자열(라벨)'과 비교한다.\n"
        "- O = 라벨대로 들림, X = 다르게 들림(메모에 들린 대로), 모르겠으면 ? 또는 빈칸(비율 계산에서 뺀다).\n"
        "- 엑셀에서 'CSV UTF-8(쉼표로 분리)'로 저장한다.\n"
        f"- 다 채우면: python t2_audit.py apply --t2 {t2_path} --sheet {sheet}\n", encoding="utf-8")
    return sheet


def reuse_sheet(t2_path, old_t2, old_sheet, out_dir=None):
    """다시 생성한 T2 에 예전 청취 판정을 옮긴다. 같은 id 의 음성 파일이 바이트까지 같고 라벨도 같으면
    O/X·메모를 그대로 쓰고, 다르면 빈칸으로 두고 새 음성을 복사한다(다시 들을 것이 위에 온다).
    예전 시트의 id 가 새 T2 에 없으면 멈춘다. 반환: (새 시트 경로, 통계)."""
    t2_path = Path(t2_path)
    out_dir = Path(out_dir) if out_dir else t2_path.parent / "t2_audit"
    if (out_dir / "t2_audit.csv").exists():
        raise FileExistsError(f"{out_dir}/t2_audit.csv 가 이미 있다 — 채운 시트를 덮어쓰지 않는다")
    new = {r["id"]: r for r in read_jsonl(t2_path)}
    old = {r["id"]: r for r in read_jsonl(old_t2)}
    with open(old_sheet, encoding="utf-8-sig") as f:
        marks = list(csv.DictReader(f))
    missing = [m["id"] for m in marks if m["id"] not in new or m["id"] not in old]
    if missing:
        raise ValueError(f"시트의 id 가 T2 에 없다: {missing[:5]}")

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    out_dir.mkdir(parents=True, exist_ok=True)
    again, kept, tiers = [], [], {"same": {}, "diff": {}}
    for m in marks:
        n, o = new[m["id"]], old[m["id"]]
        same = n["label"] == o["label"] and sha(n["wav_path"]) == sha(o["wav_path"])
        voice = (n.get("tts_voice") or "?").split("-")
        tier = voice[2] if len(voice) >= 4 else "?"
        t = tiers["same" if same else "diff"]
        t[tier] = t.get(tier, 0) + 1
        row = {k: m.get(k, "") for k in SHEET_COLS}
        row.update({"의도한 글자열(라벨)": n["label"], "기대 발음": n["canonical"]})
        if same:
            row["파일"] = "(음성 같음 — 이전 판정)"
            kept.append(row)
        else:
            row["파일"] = f"{len(again) + 1:02d}_{n['id']}.wav"
            row[OX_COL], row["메모"] = "", ""
            shutil.copyfile(n["wav_path"], out_dir / row["파일"])
            again.append(row)
    sheet = out_dir / "t2_audit.csv"
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLS)
        w.writeheader()
        w.writerows(again + kept)
    stats = {"total": len(marks), "kept": len(kept), "again": len(again),
             "label_changed": sum(new[m["id"]]["label"] != old[m["id"]]["label"] for m in marks),
             "voice_changed": sum(new[m["id"]].get("tts_voice") != old[m["id"]].get("tts_voice") for m in marks),
             "tiers": tiers}
    return sheet, stats


def _binom_cdf(k, n, p):
    """P(X ≤ k), X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(x, n, alpha=0.05):
    """이항 비율 x/n 의 정확(Clopper-Pearson) 신뢰구간. 반환 (하한, 상한)."""
    if n <= 0:
        return (0.0, 1.0)

    def solve(f):                              # f 는 p 에 대해 단조 감소, f(p) = 0 인 p
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if f(mid) > 0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if x == 0 else solve(lambda p: alpha / 2 - (1 - _binom_cdf(x - 1, n, p)))
    upper = 1.0 if x == n else solve(lambda p: _binom_cdf(x, n, p) - alpha / 2)
    return (lower, upper)


def read_verdicts(sheet):
    """시트 → {id: 'O'|'X'|None}. O·X 외(?, 빈칸)는 None."""
    out = {}
    with open(sheet, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            v = (r.get(OX_COL) or "").strip().upper()
            out[r["id"]] = v if v in ("O", "X") else None
    return out


def summarize(verdicts, n_t2):
    o = sum(v == "O" for v in verdicts.values())
    x = sum(v == "X" for v in verdicts.values())
    n = o + x
    lo, hi = clopper_pearson(x, n)
    return {"n_sheet": len(verdicts), "n_judged": n, "o": o, "x": x,
            "unsure": len(verdicts) - n, "n_t2": n_t2,
            "noise_rate": round(x / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)] if n else None,
            "x_ids": sorted(k for k, v in verdicts.items() if v == "X")}


def apply_sheet(t2_path, sheet, min_judged=30, note=""):
    """채운 시트의 결과를 T2.meta.json 의 "audit" 에 쓴다. 반환: audit 사전."""
    t2_path, sheet = Path(t2_path), Path(sheet)
    ids = {r["id"] for r in read_jsonl(t2_path)}
    verdicts = read_verdicts(sheet)
    unknown = sorted(set(verdicts) - ids)
    if unknown:
        raise ValueError(f"시트의 id 가 T2 에 없다(다른 T2 의 시트?): {unknown[:5]}")
    audit = summarize(verdicts, len(ids))
    if audit["n_judged"] < min_judged:
        raise ValueError(f"판정(O/X)이 {audit['n_judged']}개뿐이다 — {min_judged}개 이상 채운다")
    if note:
        audit["note"] = note
    audit.update(sheet=str(sheet), sheet_sha256=hashlib.sha256(sheet.read_bytes()).hexdigest()[:16],
                 applied=datetime.datetime.now().isoformat(timespec="seconds"))
    mp = meta_path(t2_path)
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"testset": "T2"}
    meta["audit"] = audit
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return audit


def format_audit(audit):
    """사람용 한 줄: '라벨 노이즈 5/50 = 10.0% (95% CI 3.3~21.8%)'."""
    if not audit or not audit.get("n_judged"):
        return None
    lo, hi = audit["ci95"]
    return (f"라벨 노이즈 {audit['x']}/{audit['n_judged']} = {100 * audit['noise_rate']:.1f}% "
            f"(95% CI {100 * lo:.1f}~{100 * hi:.1f}%, 사람 표본 청취, 모름 {audit['unsure']}개 제외"
            + (f", 주의: {audit['note']}" if audit.get("note") else "") + ")")


def main():
    ap = argparse.ArgumentParser(description="T2 라벨 노이즈 표본 청취")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet", help="청취 시트 만들기")
    s.add_argument("--t2", required=True)
    s.add_argument("--n", type=int, default=50)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out_dir", default="")
    r = sub.add_parser("reuse", help="다시 생성한 T2 에 예전 판정 옮기기(음성이 달라진 것만 다시 듣는다)")
    r.add_argument("--t2", required=True)
    r.add_argument("--old_t2", required=True)
    r.add_argument("--old_sheet", required=True)
    r.add_argument("--out_dir", default="")
    a = sub.add_parser("apply", help="채운 시트를 T2.meta.json 에 반영")
    a.add_argument("--t2", required=True)
    a.add_argument("--sheet", required=True)
    a.add_argument("--min_judged", type=int, default=30)
    a.add_argument("--note", default="", help="표본의 한계 등 평가 요약에 함께 표시할 말")
    args = ap.parse_args()
    if args.cmd == "sheet":
        sheet = make_sheet(args.t2, args.n, args.seed, args.out_dir or None)
        print(f"✅ 청취 시트: {sheet}")
    elif args.cmd == "reuse":
        sheet, st = reuse_sheet(args.t2, args.old_t2, args.old_sheet, args.out_dir or None)
        print(f"✅ {sheet}: 전체 {st['total']} · 판정 유지 {st['kept']} · 다시 들을 것 {st['again']}")
        print(f"   라벨 바뀜 {st['label_changed']} · 음성 이름 바뀜 {st['voice_changed']} · "
              f"음성 등급별 같음 {st['tiers']['same']} / 다름 {st['tiers']['diff']}")
    else:
        audit = apply_sheet(args.t2, args.sheet, args.min_judged, args.note)
        print(f"✅ {meta_path(args.t2)} ← {format_audit(audit)}")
        if audit["x_ids"]:
            print(f"   X: {', '.join(audit['x_ids'])}")


if __name__ == "__main__":
    main()

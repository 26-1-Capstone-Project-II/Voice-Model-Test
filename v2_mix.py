"""
v2_mix.py — model-v2 B 단계용 비율 샘플링·검증 지표·best 선택 규칙 (순수 파이썬, torch 불필요)
============================================================================================
기준: docs/model-v2-b-plan.md §1(Q3·Q4)·§3. train_v2.py 가 쓴다. 테스트: test_train_v2.py

비율 샘플링
  --sources "A=<zeroth>,A=data_v2/kspon,B2=<b2 run>/B2"  --mix "A=5,B2=2"
  - 연속된 7개(비율의 합)마다 A 5개, B2 2개가 정확히 들어간다. 어디서 멈춰도 비율이 유지된다.
  - 그룹 안의 소스는 합쳐서 섞으므로 크기에 비례한다.
  - 그룹 안에서는 한 바퀴를 다 돌기 전에 같은 발화가 다시 나오지 않는다. 바퀴마다 순서를 새로 섞는다.
"""

import random

from v2_metrics import (CONCEALED, MISRECOGNIZED, PRESERVED, classify_sites, edit_distance,
                        l2_tokens, site_counts)


# ────────────────────────────────────────────
# 1. 비율 샘플링
# ────────────────────────────────────────────
def parse_mix(spec):
    """"A=5,B2=2" → {"A": 5, "B2": 2}"""
    out = {}
    for item in [s.strip() for s in (spec or "").split(",") if s.strip()]:
        name, eq, w = item.partition("=")
        name, w = name.strip(), w.strip()
        if not eq or not name or not w.isdigit() or int(w) < 1:
            raise ValueError(f"--mix 형식은 그룹=양의 정수: {item!r}")
        if name in out:
            raise ValueError(f"--mix 에 그룹 {name!r} 이 두 번 나온다")
        out[name] = int(w)
    return out


def parse_group_sources(spec):
    """"A=zeroth,A=data_v2/kspon,B2=run" → [("A", "zeroth"), ("A", "data_v2/kspon"), ("B2", "run")]"""
    out = []
    for item in [s.strip() for s in (spec or "").split(",") if s.strip()]:
        name, eq, path = item.partition("=")
        if not eq or not name.strip() or not path.strip():
            raise ValueError(f"--mix 를 쓰면 --sources 는 그룹=경로: {item!r}")
        if path.strip().isdigit():
            raise ValueError(f"--mix 를 쓰면 --sources 는 그룹=경로다. 경로=배수로 보인다: {item!r}")
        out.append((name.strip(), path.strip()))
    return out


def mix_schedule(sizes, mix, n_total, seed):
    """{그룹: 발화 수}, {그룹: 비율} → [(그룹, 그룹 안 번호)] n_total 개."""
    if set(sizes) != set(mix):
        raise ValueError(f"--sources 의 그룹 {sorted(sizes)} 과 --mix 의 그룹 {sorted(mix)} 이 다르다")
    empty = [g for g, n in sizes.items() if n < 1]
    if empty:
        raise ValueError(f"발화가 없는 그룹: {empty}")
    rng = random.Random(seed)
    block = [g for g in sorted(mix) for _ in range(mix[g])]
    queue = {g: [] for g in mix}
    out = []
    while len(out) < n_total:
        rng.shuffle(block)
        for g in block:
            if not queue[g]:
                queue[g] = list(range(sizes[g]))
                rng.shuffle(queue[g])
            out.append((g, queue[g].pop()))
    return out[:n_total]


def mix_report(schedule, sizes):
    """실제 구성비: 그룹마다 뽑은 수, 비율, 서로 다른 발화 수, 몇 바퀴."""
    out = {}
    for g in sorted(sizes):
        ids = [i for gg, i in schedule if gg == g]
        out[g] = {"n": len(ids), "share": len(ids) / len(schedule) if schedule else None,
                  "unique": len(set(ids)), "pool": sizes[g], "passes": round(len(ids) / sizes[g], 2)}
    return out


# ────────────────────────────────────────────
# 2. long-form 이웃 (같은 소스 안에서만)
# ────────────────────────────────────────────
class SameSourceNeighbors:
    """records[i] 와 이어 붙일 후보 = 같은 source 의 다음 발화들. 같은 발화는 한 클립에 두 번 넣지 않는다."""

    def __init__(self, records):
        self.records = records
        self.lists, self.rank = {}, []
        for i, r in enumerate(records):
            lst = self.lists.setdefault(r["source"], [])
            self.rank.append(len(lst))
            lst.append(i)

    def candidates(self, idx, k_max):
        lst = self.lists[self.records[idx]["source"]]
        start, out, seen = self.rank[idx], [], set()
        for k in range(min(k_max, len(lst))):
            j = lst[(start + k) % len(lst)]
            wav = self.records[j]["wav_path"]
            if wav in seen:
                continue
            seen.add(wav)
            out.append(j)
        return out


# ────────────────────────────────────────────
# 3. 검증 지표
# ────────────────────────────────────────────
def corpus_rate(refs, hyps):
    n = sum(len(r) for r in refs)
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / n if n else None


def val_metrics(records, dec_texts, ctc_tokens=None):
    """검증셋 하나의 지표. 키: cer_dec, jer_l2_dec, jer_l2_ctc.
    들린 대로 라벨이고 canonical 이 있는 발화가 있으면 concealed/preserved/misrec _dec·_ctc 와 n_sites 를 더한다.

    dec_texts  디코더 출력 문자열
    ctc_tokens CTC greedy 토큰열(어절 경계 "|" 포함 가능). None 이면 CTC 지표를 내지 않는다.
    """
    if len(dec_texts) != len(records) or (ctc_tokens is not None and len(ctc_tokens) != len(records)):
        raise ValueError(f"출력 수가 발화 수와 다르다: {len(records)} / {len(dec_texts)} / "
                         f"{None if ctc_tokens is None else len(ctc_tokens)}")
    ref_l2 = [l2_tokens(r["label"]) for r in records]
    out = {"cer_dec": corpus_rate([list(r["label"].strip()) for r in records],
                                  [list(t.strip()) for t in dec_texts])}
    hyps = {"dec": [l2_tokens(t) for t in dec_texts]}
    if ctc_tokens is not None:
        hyps["ctc"] = [[t for t in toks if t != "|"] for toks in ctc_tokens]
    idx = [i for i, r in enumerate(records) if r["label_type"] != "g2p" and r.get("canonical")]
    for name, hyp in hyps.items():
        out[f"jer_l2_{name}"] = corpus_rate(ref_l2, hyp)
        if idx:
            c = site_counts([classify_sites(l2_tokens(records[i]["canonical"]), ref_l2[i], hyp[i]) for i in idx])
            out["n_sites"] = c["n_sites"]
            if c["n_sites"]:
                out[f"concealed_{name}"] = c[f"{CONCEALED}_rate"]
                out[f"preserved_{name}"] = c[f"{PRESERVED}_rate"]
                out[f"misrec_{name}"] = c[f"{MISRECOGNIZED}_rate"]
    return out


# ────────────────────────────────────────────
# 4. best 선택 (Q4)
# ────────────────────────────────────────────
def select_score(preserved_dec, clean_cer, cer_base, cer_margin):
    """낮을수록 좋다. 깨끗한 발화 CER 이 기준 + 여유 안이면 1 − 디코더 보존율(0~1),
    넘으면 1 + CER. 제약을 넘긴 체크포인트는 제약을 지킨 어떤 체크포인트보다도 뒤로 간다.
    은폐율을 쓰지 않는 이유: 틀린 발음을 엉뚱한 글자로 적어도(오인식) 은폐율은 낮아진다."""
    if clean_cer > cer_base + cer_margin:
        return 1.0 + clean_cer
    return 1.0 - preserved_dec

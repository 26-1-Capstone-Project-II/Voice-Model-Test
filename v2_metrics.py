"""
v2_metrics.py — model-v2 평가 지표 (순수 파이썬, torch·numpy 불필요)
=====================================================================
docs/model-v2-plan.md §1 의 지표를 계산한다. 편집 PC 에서도 단위 테스트
(test_v2_metrics.py)를 돌릴 수 있도록 표준 라이브러리와 jamo_utils 만 쓴다.
사용법·정의 전문: docs/model-v2-eval.md

두 층의 자모 열
  L2 (초·중·종 구분): 음절을 초성·중성·종성으로 나누고 종성 앞에 "_" 를 붙인다.
      초성 ㅇ 도 한 토큰이다. 음절열을 내는 모델(Whisper 계열)에만 적용한다.
        먹어 → ㅁ ㅓ _ㄱ ㅇ ㅓ        머거 → ㅁ ㅓ ㄱ ㅓ      (서로 다르다)
  L1 (위치 없는 자모): 초성 ㅇ 을 빼고, 초성·종성을 구분하지 않고, 겹받침을 두 자음으로 푼다.
      모델마다 모음 목록이 달라 일부 모음을 합친다(기본 ㅐ→ㅔ, ㅒ→ㅖ, ㅙ·ㅚ→ㅞ, --l1_merge).
      위치 없는 자모를 내는 CTC 음소 모델까지 모든 모델에 적용한다.
        먹어 → ㅁ ㅓ ㄱ ㅓ            머거 → ㅁ ㅓ ㄱ ㅓ      (같아진다)

보존·은폐·오인식 (계획서 §1)
  기대 발음 C, 들린 대로 정답 R, 모델 출력 H 를 같은 층의 토큰열로 바꾼 뒤
  R 을 축으로 두 번 정렬한다: align(R, C), align(R, H).
  - 자리(site) = align(R, C) 에서 연속된 불일치 구간 하나.
  - 자리마다 H 쪽 구간을 align(R, H) 로 옮겨 온다.
      H 구간 == R 구간 → 보존, H 구간 == C 구간 → 은폐, 둘 다 아니면 → 오인식.
  - 두 정렬 모두 R 을 기준열로 같은 규칙(같은 동률 처리)으로 하므로, H 가 C 와 같으면
    두 정렬이 같아져 모든 자리가 은폐로, H 가 R 과 같으면 모두 보존으로 나온다.
  - H 구간에는 그 자리의 R 토큰에 붙은 H 토큰, 자리 안쪽 틈에 끼어든 H 토큰, 그리고
    C 쪽에 삽입이 있던 틈(삭제 자리)에 끼어든 H 토큰을 넣는다. 자리 바로 앞뒤에 끼어든
    다른 글자는 그 자리의 판정에 넣지 않는다(오류율 쪽에서 센다).
  - H 구간이 비었을 때(삭제 보존, 삽입 은폐)는 자리 양옆의 R 토큰이 H 에 남아 있어야
    인정한다. 출력이 통째로 빠진 경우가 "보존"으로 잡히지 않게 하기 위해서다.
"""

import struct
import unicodedata
import zlib
from collections import Counter

from jamo_utils import CHOSUNG, JUNGSUNG, JONGSUNG, COMPOUND_JONGSUNG, decompose

# ────────────────────────────────────────────
# 1. 정규화
# ────────────────────────────────────────────
_SYL_LO, _SYL_HI = "가", "힣"          # 가 … 힣


def hangul_syllables(text):
    """NFC 정규화 후 한글 음절만 남긴 리스트. 공백·구두점·숫자·영문·낱자모는 버린다."""
    t = unicodedata.normalize("NFC", text or "")
    return [ch for ch in t if _SYL_LO <= ch <= _SYL_HI]


def count_nonhangul(text):
    """정규화에서 버려지는 문자 수(공백 제외). Whisper 원본의 숫자·구두점 출력 규모 확인용."""
    t = unicodedata.normalize("NFC", text or "")
    return sum(1 for ch in t if not (_SYL_LO <= ch <= _SYL_HI) and not ch.isspace())


# ────────────────────────────────────────────
# 2. 토큰열 (L2: 위치 구분, L1: 위치 없음)
# ────────────────────────────────────────────
CODA_PREFIX = "_"

# 겹받침 → 두 자음 (L1 에서만 푼다. L2 는 종성 한 토큰으로 둔다)
SPLIT_COMPOUND = {
    "ㄳ": ("ㄱ", "ㅅ"), "ㄵ": ("ㄴ", "ㅈ"), "ㄶ": ("ㄴ", "ㅎ"), "ㄺ": ("ㄹ", "ㄱ"),
    "ㄻ": ("ㄹ", "ㅁ"), "ㄼ": ("ㄹ", "ㅂ"), "ㄽ": ("ㄹ", "ㅅ"), "ㄾ": ("ㄹ", "ㅌ"),
    "ㄿ": ("ㄹ", "ㅍ"), "ㅀ": ("ㄹ", "ㅎ"), "ㅄ": ("ㅂ", "ㅅ"),
}
assert set(SPLIT_COMPOUND) == set(COMPOUND_JONGSUNG)

# 기본 L1 모음 병합: 앞이 대표. slplab-mfa 의 모음 목록(E, iE, oE)에 맞춘 공통 목록이다.
DEFAULT_L1_MERGE = "ㅔ=ㅐ,ㅖ=ㅒ,ㅞ=ㅙ=ㅚ"

COMPAT_JAMO = set(CHOSUNG) | set(JUNGSUNG) | set(COMPOUND_JONGSUNG)


def parse_merge(spec):
    """"ㅔ=ㅐ,ㅞ=ㅙ=ㅚ" → {"ㅐ": "ㅔ", "ㅙ": "ㅞ", "ㅚ": "ㅞ"}. 각 묶음의 첫 자모가 대표."""
    table = {}
    for group in (spec or "").split(","):
        members = [m.strip() for m in group.split("=") if m.strip()]
        if not members:
            continue
        for m in members:
            if m not in COMPAT_JAMO:
                raise ValueError(f"병합 규칙의 자모가 아님: {m!r} (규칙 {spec!r})")
        for m in members[1:]:
            table[m] = members[0]
    return table


DEFAULT_MERGE_TABLE = parse_merge(DEFAULT_L1_MERGE)


def l2_tokens(text):
    """초·중·종 구분 토큰열. 초성 ㅇ 포함, 종성은 "_" 접두."""
    out = []
    for ch in hangul_syllables(text):
        cho, jung, jong = decompose(ch)
        out.append(cho)
        out.append(jung)
        if jong:
            out.append(CODA_PREFIX + jong)
    return out


def l1_from_jamo(tokens, merge=None):
    """호환 자모 토큰열 → L1 토큰열 (겹받침 풀기 + 모음 병합)."""
    merge = DEFAULT_MERGE_TABLE if merge is None else merge
    out = []
    for t in tokens:
        out.extend(SPLIT_COMPOUND.get(t, (t,)))
    return [merge.get(t, t) for t in out]


def l1_tokens(text, merge=None):
    """음절열 → L1 토큰열. 초성 ㅇ 을 빼고 초성·종성을 구분하지 않는다."""
    jamo = []
    for ch in hangul_syllables(text):
        cho, jung, jong = decompose(ch)
        if cho != "ㅇ":
            jamo.append(cho)
        jamo.append(jung)
        if jong:
            jamo.append(jong)
    return l1_from_jamo(jamo, merge)


# ────────────────────────────────────────────
# 3. CTC 음소 모델 출력 → 호환 자모
# ────────────────────────────────────────────
CTC_SPECIAL = {"|", "<pad>", "<unk>", "<s>", "</s>", "[PAD]", "[UNK]"}

# 첫가끝(조합형) 자모 → 호환 자모. slplab-l2 어휘에 일부 섞여 있다.
_CONJ_ONSET = {chr(0x1100 + k): c for k, c in enumerate(CHOSUNG)}
_CONJ_VOWEL = {chr(0x1161 + k): v for k, v in enumerate(JUNGSUNG)}
_CONJ_CODA = {chr(0x11A8 + k): c for k, c in enumerate(JONGSUNG[1:])}
_ONSET_IEUNG = chr(0x110B)     # 초성 ㅇ(자리표시) — L1 에서 뺀다


def ctc_jamo_to_compat(raw):
    """slplab-l2 (wav2vec2-XLSR-300m_KoreanPhonene_spoken_by_foreigners) 토큰 → 호환 자모.

    어휘는 대부분 호환 자모(위치 구분 없음, 초성 ㅇ 없음)이고 첫가끝 자모가 일부 섞여 있다.
    반환: (자모 리스트, 매핑 못 한 토큰 리스트)
    """
    out, unmapped = [], []
    for t in raw:
        if t in CTC_SPECIAL or t == _ONSET_IEUNG:
            continue
        if t in COMPAT_JAMO:
            out.append(t)
        elif t in _CONJ_ONSET:
            out.append(_CONJ_ONSET[t])
        elif t in _CONJ_VOWEL:
            out.append(_CONJ_VOWEL[t])
        elif t in _CONJ_CODA:
            out.append(_CONJ_CODA[t])
        else:
            unmapped.append(t)
    return out, unmapped


# slplab-mfa (wav2vec2-xls-r-300m_phone-mfa_korean) 음소 기호 → 호환 자모.
# 모델 카드에 표가 없어 기호 모양으로 정한 **추정 매핑**이다(docs/model-v2-eval.md §5).
#   평음 B D G J S, 경음 BB DD GG JJ SS, 격음 Ph Th Kh CHh, 종성 불파음 p t k,
#   ㄹ 은 R(초성 탄음)·L(종성 설측음) 둘 다 ㄹ.
#   모음은 7모음 체계: E = ㅐ/ㅔ, iE = ㅒ/ㅖ, oE = ㅙ/ㅞ/ㅚ → L1 기본 병합의 대표 자모로 둔다.
MFA_TO_JAMO = {
    "B": "ㅂ", "BB": "ㅃ", "Ph": "ㅍ", "p": "ㅂ",
    "D": "ㄷ", "DD": "ㄸ", "Th": "ㅌ", "t": "ㄷ",
    "G": "ㄱ", "GG": "ㄲ", "Kh": "ㅋ", "k": "ㄱ",
    "J": "ㅈ", "JJ": "ㅉ", "CHh": "ㅊ",
    "S": "ㅅ", "SS": "ㅆ", "H": "ㅎ",
    "M": "ㅁ", "N": "ㄴ", "NG": "ㅇ", "L": "ㄹ", "R": "ㄹ",
    "A": "ㅏ", "E": "ㅔ", "EO": "ㅓ", "EU": "ㅡ", "I": "ㅣ", "O": "ㅗ", "U": "ㅜ",
    "iA": "ㅑ", "iE": "ㅖ", "iEO": "ㅕ", "iO": "ㅛ", "iU": "ㅠ",
    "oA": "ㅘ", "oE": "ㅞ", "uEO": "ㅝ", "uI": "ㅟ", "euI": "ㅢ",
}


def mfa_to_compat(raw):
    """slplab-mfa 음소 기호열 → 호환 자모. 반환: (자모 리스트, 매핑 못 한 토큰 리스트)"""
    out, unmapped = [], []
    for t in raw:
        if t in CTC_SPECIAL:
            continue
        j = MFA_TO_JAMO.get(t)
        if j is None:
            unmapped.append(t)
        else:
            out.append(j)
    return out, unmapped


TOKEN_MAPPERS = {"jamo": ctc_jamo_to_compat, "mfa": mfa_to_compat}


# ────────────────────────────────────────────
# 4. 편집 거리·정렬
# ────────────────────────────────────────────
def edit_distance(ref, hyp):
    """토큰 단위 Levenshtein 거리 (대치·삽입·삭제 비용 1)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                cur[j] = prev[j - 1]
            else:
                a, b, c = prev[j - 1], prev[j], cur[j - 1]
                cur[j] = 1 + (a if a <= b and a <= c else (b if b <= c else c))
        prev = cur
    return prev[m]


def align(ref, hyp):
    """Levenshtein 정렬. 반환: 앞에서부터의 연산 리스트 [(op, i, j)].

    op: "eq"·"sub"(ref[i]↔hyp[j]), "del"(ref[i] 가 hyp 에 없음, j=None),
        "ins"(hyp[j] 가 끼어듦, i=None).
    동률 처리(결정적): 끝에서 거꾸로 따라가며 대각(일치·대치) > 삭제 > 삽입 순으로 고른다.
    """
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri, row, up = ref[i - 1], d[i], d[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                row[j] = up[j - 1]
            else:
                row[j] = 1 + min(up[j - 1], up[j], row[j - 1])
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = ref[i - 1] == hyp[j - 1]
            if same and d[i][j] == d[i - 1][j - 1]:
                ops.append(("eq", i - 1, j - 1)); i -= 1; j -= 1; continue
            if not same and d[i][j] == d[i - 1][j - 1] + 1:
                ops.append(("sub", i - 1, j - 1)); i -= 1; j -= 1; continue
        if i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", i - 1, None)); i -= 1; continue
        ops.append(("ins", None, j - 1)); j -= 1
    ops.reverse()
    return ops


def error_counts(ref, hyp):
    """정렬 연산에서 대치·삭제·삽입 개수와 쌍을 센다 (오류 상위 표용)."""
    subs, dels, inss = [], [], []
    for op, i, j in align(ref, hyp):
        if op == "sub":
            subs.append((ref[i], hyp[j]))
        elif op == "del":
            dels.append(ref[i])
        elif op == "ins":
            inss.append(hyp[j])
    return subs, dels, inss


# ────────────────────────────────────────────
# 5. 보존·은폐·오인식
# ────────────────────────────────────────────
PRESERVED, CONCEALED, MISRECOGNIZED = "preserved", "concealed", "misrecognized"
VERDICTS = (PRESERVED, CONCEALED, MISRECOGNIZED)


def _index_by_ref(ops, hyp, n_ref):
    """align(R, X) 를 R 위치 기준으로 색인한다.
    at[p]  = R[p] 에 붙은 X 토큰 (삭제면 None)
    gap[g] = R[g] 앞(틈 g)에 끼어든 X 토큰 리스트 (g = n_ref 는 끝)"""
    at = [None] * n_ref
    gap = [[] for _ in range(n_ref + 1)]
    r = 0
    for op, i, j in ops:
        if op == "ins":
            gap[r].append(hyp[j])
        else:
            if op != "del":
                at[i] = hyp[j]
            r = i + 1
    return at, gap


def classify_sites(canonical, asheard, hyp):
    """C(기대 발음)·R(들린 대로 정답)·H(출력) 토큰열 → 자리별 판정 리스트.

    각 원소: {"r_pos", "C", "R", "H", "verdict"} (C·R·H 는 해당 구간 토큰을 이어 붙인 문자열)
    C 와 R 이 같으면 빈 리스트.
    """
    C, R, H = list(canonical), list(asheard), list(hyp)
    h_at, h_gap = _index_by_ref(align(R, H), H, len(R))

    # align(R, C) 의 연속 불일치 구간 → 자리
    runs, run, r = [], [], 0
    for op, i, j in align(R, C):
        if op == "eq":
            if run:
                runs.append(run); run = []
            r = i + 1
        elif op == "ins":                       # C 에만 있는 토큰 (R 에서 빠진 소리)
            run.append(("ins", r, C[j]))
        else:                                   # sub: R[i]↔C[j], del: R 에만 있는 토큰
            run.append((op, i, C[j] if op == "sub" else None))
            r = i + 1
    if run:
        runs.append(run)

    sites = []
    for run in runs:
        pos = [p for kind, p, _ in run if kind != "ins"]
        ins_gaps = {p for kind, p, _ in run if kind == "ins"}
        r0 = min(pos + list(ins_gaps))
        r1 = max([p + 1 for p in pos] + list(ins_gaps))
        r_seg = R[r0:r1]
        c_seg = [tok for kind, _, tok in run if kind != "del"]
        take_gaps = set(range(r0 + 1, r1)) | ins_gaps
        h_seg = []
        for g in range(r0, r1 + 1):
            if g in take_gaps:
                h_seg.extend(h_gap[g])
            if g < r1 and h_at[g] is not None:
                h_seg.append(h_at[g])

        anchored = ((r0 == 0 or h_at[r0 - 1] is not None)
                    and (r1 == len(R) or h_at[r1] is not None))
        if h_seg == r_seg and (h_seg or anchored):
            verdict = PRESERVED
        elif h_seg == c_seg and (h_seg or anchored):
            verdict = CONCEALED
        else:
            verdict = MISRECOGNIZED
        sites.append({"r_pos": r0, "C": "".join(c_seg), "R": "".join(r_seg),
                      "H": "".join(h_seg), "verdict": verdict})
    return sites


def site_counts(site_lists):
    """여러 발화의 자리 판정을 합산한다 (말뭉치 단위)."""
    counts = {v: 0 for v in VERDICTS}
    n_utt = 0
    for sites in site_lists:
        if sites:
            n_utt += 1
        for s in sites:
            counts[s["verdict"]] += 1
    n = sum(counts.values())
    out = {"n_sites": n, "n_utts": n_utt, **counts}
    for v in VERDICTS:
        out[f"{v}_rate"] = (counts[v] / n) if n else None
    return out


# ────────────────────────────────────────────
# 6. noise-only 환각 (앱 confidenceFloor 대조)
# ────────────────────────────────────────────
def count_letters(text):
    """글자(한글·낱자모·영문·숫자 등 isalnum) 수. 구두점·기호·공백은 세지 않는다."""
    return sum(1 for ch in unicodedata.normalize("NFC", text or "") if ch.isalnum())


def _mean_or_none(xs):
    return sum(xs) / len(xs) if xs else None


# 앱(WhisperKit 0.18) DecodingOptions 의 기본값: compressionRatioThreshold, temperatureIncrementOnFallback × 5회, topK
FALLBACK = {"threshold": 2.4, "temperatures": (0.2, 0.4, 0.6, 0.8, 1.0), "top_k": 5}


def token_compression_ratio(token_ids):
    """토큰 번호 열의 압축률 = 원래 크기 ÷ 압축 크기. 같은 말이 반복될수록 크다.

    WhisperKit 의 TextUtilities.compressionRatio(of: [Int]) 와 같은 계산이다: Int32 로 늘어놓고 헤더 없는
    deflate(Apple .zlib, 레벨 5)로 압축한다. 특수 토큰은 부르는 쪽에서 뺀다. openai-whisper 의 글자 기준과 다르다.
    빈 열은 0 (폴백하지 않음). 앱이 빈 열을 어떻게 처리하는지는 기기에서 확인하지 못했다.
    """
    ids = list(token_ids)
    if not ids:
        return 0.0
    data = struct.pack(f"<{len(ids)}i", *ids)
    z = zlib.compressobj(5, zlib.DEFLATED, -15)
    return len(data) / len(z.compress(data) + z.flush())


def decode_with_fallback(decode, threshold, temperatures):
    """decode(온도) → {"tokens": [...], ...}. 온도 0 으로 먼저 풀고, 압축률이 threshold 를 넘으면 온도를 올려 다시 푼다.

    WhisperKit 처럼 끝까지 넘으면 마지막 결과를 쓴다. 반환: (쓸 결과, 온도 0 결과, 다시 푼 횟수, 쓸 결과의 압축률).
    """
    first = out = decode(0.0)
    ratio, tries = token_compression_ratio(out["tokens"]), 0
    for temp in temperatures:
        if ratio <= threshold:
            break
        out, tries = decode(temp), tries + 1
        ratio = token_compression_ratio(out["tokens"])
    return out, first, tries, ratio


def allow_first_eot(rows):
    """소음만 클립의 행을 '첫 토큰에서 종료(EOT) 허용' 디코딩의 행으로 바꾼다.

    Whisper 생성 설정의 begin_suppress_tokens 는 첫 토큰 EOT 를 막는다. 그러면 '말 없음'으로 끝내려는 모델도
    차선 토큰을 낸다. 앱(WhisperKit, suppressBlank=false)은 막지 않는다. greedy 라서 EOT 가 1순위였으면(first_eot)
    빈 출력이고, 아니면 출력이 같다. 판정이 없는 행(CTC 출력, 이 기능 이전의 rows)이 하나라도 있으면 None.
    """
    if not rows or any(r.get("first_eot") is None for r in rows):
        return None
    return [dict(r, hyp="", n_out=0, avg_logprob=None) if r["first_eot"]
            else dict(r, avg_logprob=r.get("avg_logprob_eot")) for r in rows]


def noise_only_stats(rows, kind, floor, top=5):
    """소음만 넣은 클립 집계. rows: {"hyp", "n_out", "avg_logprob"} (eval_v2.run_noise_only).

    환각 = 글자를 하나라도 낸 클립. 음절 출력 모델은 원문에 글자(isalnum)가 1개 이상,
      CTC 모델은 자모로 매핑된 토큰이 1개 이상(n_out). 구두점만 낸 클립('.')은 환각이 아니다.
    구 정의(legacy) = 원문에서 공백을 뺀 문자가 2개 이상(CTC 는 자모 2개 이상).
      diagnose_farfield_baseline.py·docs/phase0-findings.md §5 와 같은 정의로, 비교용으로만 남긴다.
      구두점까지 세므로 '응.' 은 환각, '아' 는 환각 아님이 되는 결함이 있다.
    게이트 통과 = 환각 중 avgLogProb ≥ floor (앱이 거르지 못함).
    앱 노출 = 환각이면서 게이트를 통과한 클립 ÷ 전체 클립 (앱 화면에 뜨는 비율).
    """
    n = len(rows)

    def letters(r):
        return count_letters(r.get("hyp")) if kind == "syllable" else (r.get("n_out") or 0)

    hall = [r for r in rows if letters(r) >= 1]
    legacy = [r for r in rows if (r.get("n_out") or 0) >= 2]
    out = {"n": n, "n_halluc": len(hall),
           "halluc_rate": len(hall) / n if n else None,
           "halluc_rate_legacy": len(legacy) / n if n else None,
           "top_outputs": [[h, c] for h, c in Counter(r.get("hyp") or "" for r in rows).most_common(top)]}
    if kind == "syllable":
        lps = [r["avg_logprob"] for r in hall if r.get("avg_logprob") is not None]
        mean = _mean_or_none(lps)
        passed = sum(lp >= floor for lp in lps)
        mean_leg = _mean_or_none([r["avg_logprob"] for r in legacy if r.get("avg_logprob") is not None])
        # 확신도가 없는 음절 출력(하이브리드 모델의 CTC 헤드)은 게이트를 잴 수 없다 → 노출도 None.
        # 환각이 하나도 없으면 확신도와 상관없이 노출 0.
        exposed = (passed / n) if (n and (lps or not hall)) else None
        out.update(avg_logprob_when_halluc=mean, confidence_floor=floor,
                   margin=(floor - mean) if mean is not None else None,
                   gate_pass_rate=(passed / len(lps)) if lps else None,
                   app_exposed_rate=exposed,
                   avg_logprob_when_halluc_legacy=mean_leg)
    return out

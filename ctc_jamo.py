"""
ctc_jamo.py — model-v2 CTC 자모 헤드의 어휘·인코딩·디코딩 (순수 파이썬, torch 불필요)
=====================================================================================
docs/model-v2-plan.md §4: "CTC 타깃은 label 을 초성·중성·종성 구분 자모로 분해한 열이다."
어휘는 평가 도구의 L2 토큰(v2_metrics.l2_tokens)과 같다. 그래서 CTC 출력은 변환 없이 L2 로 채점된다.

  0      <blank>     CTC blank
  1      |           어절 경계 (공백)
  2~20   초성 19     ㄱ ㄲ ㄴ … ㅎ   (초성 ㅇ 포함)
  21~41  중성 21     ㅏ ㅐ … ㅣ
  42~68  종성 27     _ㄱ _ㄲ _ㄳ … _ㅎ  (겹받침 포함, "_" 접두로 초성과 구분)

  "먹어 봐" → ㅁ ㅓ _ㄱ ㅇ ㅓ | ㅂ ㅘ

- 한글 음절이 아닌 문자(숫자·영문·구두점·낱자모)는 CTC 타깃에서 뺀다. 디코더 라벨에는 그대로 남는다.
- 출력 토큰열 → 음절: 잘 짜인 열(초성+중성[+종성])은 음절로 정확히 되돌린다. 짝이 맞지 않는
  토큰(초성만, 중성만, 앞 음절 없는 종성)은 호환 자모 낱글자로 남긴다. 평가의 음절 정규화가
  낱자모를 버리므로 오류로 세지고, "버린 출력" 열에 나타난다.
"""

import hashlib
import math
import unicodedata

from jamo_utils import CHOSUNG, JUNGSUNG, JONGSUNG, compose
from v2_metrics import CODA_PREFIX, l2_tokens

BLANK = "<blank>"
SPACE = "|"
ONSETS = list(CHOSUNG)                                   # 19
VOWELS = list(JUNGSUNG)                                  # 21
CODAS = [CODA_PREFIX + j for j in JONGSUNG[1:]]          # 27 (JONGSUNG[0] 은 "종성 없음")

VOCAB = [BLANK, SPACE] + ONSETS + VOWELS + CODAS
TOKEN2ID = {t: i for i, t in enumerate(VOCAB)}
BLANK_ID = TOKEN2ID[BLANK]
SPACE_ID = TOKEN2ID[SPACE]
VOCAB_SIZE = len(VOCAB)
assert VOCAB_SIZE == 69 and len(TOKEN2ID) == VOCAB_SIZE

_ONSET_SET, _VOWEL_SET, _CODA_SET = set(ONSETS), set(VOWELS), set(CODAS)


def vocab_signature():
    """어휘 지문. 헤드 가중치 파일과 함께 저장해, 어휘가 바뀐 코드로 옛 헤드를 읽는 사고를 막는다."""
    return hashlib.sha256("\n".join(VOCAB).encode("utf-8")).hexdigest()[:16]


# ────────────────────────────────────────────
# 1. 라벨 → CTC 타깃
# ────────────────────────────────────────────
def text_to_tokens(text):
    """한글 음절열 → (L2 토큰열 + 어절 경계, 버린 문자 수).

    어절은 공백으로 나눈다. 어절 안의 한글 음절이 아닌 문자는 버리고(수를 센다),
    한글 음절이 하나도 없는 어절은 통째로 빠진다. 공백은 세지 않는다.
    """
    t = unicodedata.normalize("NFC", text or "")
    out, dropped = [], 0
    for word in t.split():
        toks = l2_tokens(word)
        dropped += sum(1 for ch in word if not ("가" <= ch <= "힣"))
        if not toks:
            continue
        if out:
            out.append(SPACE)
        out.extend(toks)
    return out, dropped


def encode(text):
    """한글 음절열 → (CTC 타깃 id 리스트, 버린 문자 수)."""
    toks, dropped = text_to_tokens(text)
    return [TOKEN2ID[t] for t in toks], dropped


def min_frames(ids):
    """CTC 정렬에 필요한 최소 프레임 수 = 길이 + 같은 토큰이 연달아 나온 횟수(사이에 blank 필요)."""
    return len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)


# ────────────────────────────────────────────
# 2. 오디오 길이 → 인코더 프레임 수
# ────────────────────────────────────────────
SR = 16000
HOP = 160                 # Whisper log-mel 홉 (10 ms)
MAX_MEL = 3000            # 30초 창
ENC_STRIDE = 2            # 인코더 conv2 stride 2 → 20 ms 프레임, 최대 1500


def encoder_frames(n_samples, sr=SR):
    """실제 오디오 길이에 해당하는 인코더 출력 프레임 수 (30초 패딩 부분 제외).

    mel 프레임 = ceil(샘플 / 160) (최대 3000), 인코더 conv2(커널 3, stride 2, 패딩 1) → ceil(mel / 2).
    """
    if sr != SR:
        n_samples = int(round(n_samples * SR / sr))
    mel = min(MAX_MEL, max(1, math.ceil(n_samples / HOP)))
    return (mel + ENC_STRIDE - 1) // ENC_STRIDE


# ────────────────────────────────────────────
# 3. CTC 출력 → 토큰열 → 음절
# ────────────────────────────────────────────
def collapse(frame_ids):
    """프레임별 argmax id → greedy CTC 토큰열 (반복 축약 → blank 제거, 어절 경계 정리)."""
    out, prev = [], None
    for i in frame_ids:
        i = int(i)
        if i != prev and i != BLANK_ID:
            out.append(VOCAB[i])
        prev = i
    # 앞뒤·연속 경계 정리
    clean = []
    for t in out:
        if t == SPACE and (not clean or clean[-1] == SPACE):
            continue
        clean.append(t)
    while clean and clean[-1] == SPACE:
        clean.pop()
    return clean


def tokens_to_text(tokens):
    """L2 토큰열(+어절 경계) → 한글 음절열. 짝이 맞지 않는 토큰은 호환 자모 낱글자로 남긴다.

    반환: (텍스트, 낱글자로 남긴 토큰 수)
    """
    out, stray = [], 0
    cho = None            # 모음을 기다리는 초성
    syl = None            # [초성, 중성] — 종성을 받을 수 있는 열린 음절

    def flush():
        nonlocal cho, syl, stray
        if syl is not None:
            out.append(compose(syl[0], syl[1]))
            syl = None
        if cho is not None:
            out.append(cho)
            stray += 1
            cho = None

    for t in tokens:
        if t == SPACE:
            flush()
            if out and out[-1] != " ":
                out.append(" ")
        elif t in _ONSET_SET:
            flush()
            cho = t
        elif t in _VOWEL_SET:
            if cho is not None:              # 초성은 들어올 때 앞 음절을 닫았으므로 syl 은 비어 있다
                syl, cho = [cho, t], None
            else:
                flush()
                out.append(t)
                stray += 1
        elif t in _CODA_SET:
            jong = t[len(CODA_PREFIX):]
            if syl is not None and cho is None:
                out.append(compose(syl[0], syl[1], jong))
                syl = None
            else:
                flush()
                out.append(jong)
                stray += 1
        else:
            raise ValueError(f"CTC 어휘에 없는 토큰: {t!r}")
    flush()
    return "".join(out).strip(), stray


def decode(frame_ids):
    """프레임별 argmax id → (음절 텍스트, 토큰열, 낱글자 수)."""
    toks = collapse(frame_ids)
    text, stray = tokens_to_text(toks)
    return text, toks, stray

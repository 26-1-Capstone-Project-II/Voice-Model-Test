"""
mispron_synth.py — 합성 오발음(B2 학습용 · T2 시험용) 텍스트 단계와 규칙 (순수 파이썬)
=====================================================================================
계획서 docs/model-v2-plan.md §3.2, 사용법·정의 전문은 docs/model-v2-synth.md.

기대 발음열(G2P 결과)의 자모를 일부러 바꾼 글자열과, "어느 자리를 무엇에서 무엇으로 바꿨는지"
기록을 만든다. TTS 합성과 인식기 필터는 make_synth_mispron.py(학습 서버)가 하고,
이 모듈은 torch·numpy 없이 도는 부분만 둔다(편집 PC 에서 test_mispron_synth.py 로 확인).

  1. 설정·혼동 통계      load_config, load_confusion
  2. 교란기             perturb_utterance, plan_sentence (기록: apply_records, verify_records)
  3. 충실도(텍스트)      G2P 를 다시 적용해도 변하지 않는 글자열만 남긴다 (PerturbContext.fixed)
  4. 분리 규칙          validate_engines(엔진 라이선스·배타), check_split(문장·단어·교란 어절 배타)
  5. 인식기 판정·집계    judge_recognition, drop_table

기록 형식 (perturbations 의 원소)
  자모 교란: {"type", "subtype", "slot": onset|vowel|coda, "eojeol", "char", "syl",
             "from", "to", "c_syl", "r_syl"}
     eojeol = 어절 번호(0부터), char = 어절 안 글자 번호, syl = 문장 전체 한글 음절 번호.
     from/to 는 호환 자모, "" 는 없음(초성 자리면 초성 ㅇ, 종성 자리면 받침 없음).
  어절 교란: {"type": segmented|nonsense, "subtype", "eojeol", "from", "to"[, "units"]}
     from/to 는 어절의 한글 부분(앞뒤 구두점 제외). 음절 수는 바뀌지 않는다.
"""

import json
import random
import re
import zlib
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import v2_metrics as M
from jamo_utils import CHOSUNG, JUNGSUNG, JONGSUNG, compose, decompose

CONFIG_FORMAT = "synth_mispron_config_v1"
CONFUSION_FORMAT = "mispron_confusion_v1"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "synth_mispron.json"

TYPES = ("consonant_sub", "vowel_sub", "drop_add", "segmented", "nonsense")
JAMO_TYPES = ("consonant_sub", "vowel_sub", "drop_add")
EOJEOL_TYPES = ("segmented", "nonsense")
TYPE_KO = {"consonant_sub": "자음 대치", "vowel_sub": "모음 대치", "drop_add": "탈락·첨가",
           "segmented": "끊어 읽기", "nonsense": "무의미 음절열", "none": "(오류 없음)"}
DROP_ADD_SUBTYPES = ("onset_drop", "coda_drop", "onset_add", "coda_add")

LABEL_TYPE = "synthetic_asheard"
SOURCE = "synth_mispron"

ONSETS = [c for c in CHOSUNG if c != "ㅇ"]          # 초성 ㅇ 은 '없음'("")으로 다룬다
CODAS = [c for c in JONGSUNG if c.strip()]


class ConfigError(ValueError):
    pass


class EngineRuleError(ValueError):
    pass


class SplitRuleError(ValueError):
    pass


# ────────────────────────────────────────────
# 0. 한글 도우미
# ────────────────────────────────────────────
def is_syl(ch):
    return "가" <= ch <= "힣"


def core(tok):
    """어절의 한글 음절만 이은 것 (구두점·영문·숫자 제외)."""
    return "".join(ch for ch in tok if is_syl(ch))


def norm_space(text):
    return " ".join((text or "").split())


_CORE_RE = re.compile(r"^([^가-힣]*)([가-힣]+)([^가-힣]*)$")


def split_core(tok):
    """'먹을까?' → ('', '먹을까', '?'). 한글 사이에 다른 글자가 끼어 있으면 None."""
    m = _CORE_RE.match(tok)
    return m.groups() if m else None


def split_syl(ch):
    cho, jung, jong = decompose(ch)
    return cho, jung, jong or ""


def slot_value(ch, slot):
    cho, jung, jong = split_syl(ch)
    if slot == "onset":
        return "" if cho == "ㅇ" else cho
    if slot == "vowel":
        return jung
    if slot == "coda":
        return jong
    raise ValueError(slot)


def edit_syllable(ch, slot, to):
    cho, jung, jong = split_syl(ch)
    if slot == "onset":
        cho = to or "ㅇ"
    elif slot == "vowel":
        jung = to
    elif slot == "coda":
        jong = to
    else:
        raise ValueError(slot)
    return compose(cho, jung, jong or None)


def syl_index(tokens):
    """(어절 번호, 글자 번호) → 문장 전체 한글 음절 번호."""
    idx, g = {}, 0
    for w, tok in enumerate(tokens):
        for c, ch in enumerate(tok):
            if is_syl(ch):
                idx[(w, c)] = g
                g += 1
    return idx


def item_rng(*parts):
    """프로세스와 무관한 고정 시드 rng (파이썬 hash() 는 실행마다 바뀌어 쓰지 않는다)."""
    return random.Random(zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")))


# ────────────────────────────────────────────
# 1. 설정·혼동 통계
# ────────────────────────────────────────────
def _strip_doc(obj):
    if isinstance(obj, dict):
        return {k: _strip_doc(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_doc(v) for v in obj]
    return obj


def _weights(d, where, allowed=None):
    if not isinstance(d, dict) or not d:
        raise ConfigError(f"{where}: 가중치 사전이 비었거나 형식이 아님")
    out = {}
    for k, v in d.items():
        if allowed is not None and k not in allowed:
            raise ConfigError(f"{where}: 모르는 키 {k!r} (허용: {', '.join(allowed)})")
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ConfigError(f"{where}.{k}: 숫자가 아님 ({v!r})")
        if v < 0:
            raise ConfigError(f"{where}.{k}: 음수 가중치 {v}")
        out[k] = v
    if sum(out.values()) <= 0:
        raise ConfigError(f"{where}: 가중치 합이 0")
    return out


def _check_jamo(items, allowed, where):
    for j in items:
        if j not in allowed:
            raise ConfigError(f"{where}: 쓸 수 없는 자모 {j!r}")


def validate_config(cfg):
    """설정을 검사하고 정규화한 사본과 경고 목록을 돌려준다. 규칙 위반은 ConfigError."""
    cfg = _strip_doc(cfg)
    if cfg.get("format") != CONFIG_FORMAT:
        raise ConfigError(f"format 이 {CONFIG_FORMAT!r} 가 아님: {cfg.get('format')!r}")
    warns = []
    cfg["type_weights"] = _weights(cfg.get("type_weights"), "type_weights", TYPES)
    for t in TYPES:
        cfg["type_weights"].setdefault(t, 0.0)

    ne = cfg.get("n_errors") or {}
    dists = {}
    for split in ("train", "test"):
        raw = _weights(ne.get(split), f"n_errors.{split}")
        d = {}
        for k, v in raw.items():
            try:
                n = int(k)
            except ValueError:
                raise ConfigError(f"n_errors.{split}: 개수 키가 정수가 아님 ({k!r})")
            if n < 0:
                raise ConfigError(f"n_errors.{split}: 음수 개수 {n}")
            if v > 0:
                d[n] = v
        dists[split] = d
    if set(dists["test"]) != {1}:
        raise ConfigError("n_errors.test 는 발화당 오류 1개만 허용한다(보존율을 깨끗하게 재기 위해): "
                          f"{dists['test']}")
    if dists["train"].get(0, 0) <= 0:
        raise ConfigError("n_errors.train 에 0개 가중치가 있어야 한다(오류 0개 발화가 섞여야 "
                          "'항상 바꿔 적는' 쪽으로 치우치지 않는다)")
    if max(dists["train"]) > 3:
        warns.append(f"n_errors.train 최대 {max(dists['train'])}개 — 계획(0~3개)보다 많다")
    cfg["n_errors"] = dists

    cfg["min_gap_syllables"] = int(cfg.get("min_gap_syllables", 1))
    cfg["max_tries_per_error"] = int(cfg.get("max_tries_per_error", 60))
    if cfg["min_gap_syllables"] < 0 or cfg["max_tries_per_error"] < 1:
        raise ConfigError("min_gap_syllables ≥ 0, max_tries_per_error ≥ 1 이어야 한다")

    cs = cfg.get("consonant_sub") or {}
    cs["subtype_weights"] = _weights(cs.get("subtype_weights"), "consonant_sub.subtype_weights")
    cs["slot_weights"] = _weights(cs.get("slot_weights"), "consonant_sub.slot_weights",
                                  ("onset", "coda"))
    for slot, allowed in (("onset", ONSETS), ("coda", CODAS)):
        groups = cs.get(slot) or {}
        for sub, gs in groups.items():
            if sub not in cs["subtype_weights"]:
                raise ConfigError(f"consonant_sub.{slot}.{sub}: subtype_weights 에 없는 세부 유형")
            for g in gs:
                _check_jamo(g, allowed, f"consonant_sub.{slot}.{sub}")
        cs[slot] = groups
    cfg["consonant_sub"] = cs

    vs = cfg.get("vowel_sub") or {}
    nb = vs.get("neighbors") or {}
    _check_jamo(nb.keys(), JUNGSUNG, "vowel_sub.neighbors")
    merge = M.parse_merge((cfg.get("filter") or {}).get("l1_merge", M.DEFAULT_L1_MERGE))
    for x, ys in nb.items():
        _check_jamo(ys, JUNGSUNG, f"vowel_sub.neighbors.{x}")
        for y in ys:
            if y == x:
                raise ConfigError(f"vowel_sub.neighbors.{x}: 자기 자신")
            if merge.get(x, x) == merge.get(y, y):
                warns.append(f"모음 대치 {x}→{y} 는 L1 병합 묶음 안이라 인식기로 검증되지 않는다")
    cfg["vowel_sub"] = {"neighbors": nb}

    da = cfg.get("drop_add") or {}
    da["subtype_weights"] = _weights(da.get("subtype_weights"), "drop_add.subtype_weights",
                                     DROP_ADD_SUBTYPES)
    _check_jamo(da.get("onset_add_inventory") or [], ONSETS, "drop_add.onset_add_inventory")
    _check_jamo(da.get("coda_add_inventory") or [], CODAS, "drop_add.coda_add_inventory")
    cfg["drop_add"] = da

    sg = cfg.get("segmented") or {}
    gap = sg.get("gap_ms", [80, 200])
    if not (isinstance(gap, list) and len(gap) == 2 and 0 <= gap[0] <= gap[1]):
        raise ConfigError(f"segmented.gap_ms 는 [최소, 최대] (ms): {gap!r}")
    sg.setdefault("join_gap_ms", 60)
    sg.setdefault("trim_top_db", 35)
    cfg["segmented"] = sg

    ns = cfg.get("nonsense") or {}
    if not (2 <= int(ns.get("min_syllables", 2)) <= int(ns.get("max_syllables", 5))):
        raise ConfigError("nonsense: 2 ≤ min_syllables ≤ max_syllables 이어야 한다")
    _check_jamo(ns.get("onsets") or [], CHOSUNG, "nonsense.onsets")
    _check_jamo(ns.get("vowels") or [], JUNGSUNG, "nonsense.vowels")
    _check_jamo(ns.get("codas") or [], CODAS, "nonsense.codas")
    if not ns.get("onsets") or not ns.get("vowels"):
        raise ConfigError("nonsense.onsets·vowels 가 비었다")
    if not 0 <= float(ns.get("coda_prob", 0.3)) <= 1:
        raise ConfigError("nonsense.coda_prob 는 0~1")
    ns.setdefault("max_tries", 300)
    cfg["nonsense"] = ns

    eng = cfg.get("engines") or {}
    gc = eng.get("gcloud")
    if gc is not None:
        voices = gc.get("voices")
        if not (isinstance(voices, list) and voices and all(isinstance(v, str) and v for v in voices)):
            raise ConfigError(f"engines.gcloud.voices 는 음성 이름 목록: {voices!r}")
        tiers = gc.get("allowed_tiers", ["Standard", "Wavenet"])
        bad = [v for v in voices if v.split("-")[2:3] and v.split("-")[2] not in tiers]
        if bad:
            raise ConfigError(f"engines.gcloud.voices 에 허용 등급({tiers}) 밖의 음성: {bad} "
                              f"(무료 사용량이 있는 Standard·WaveNet 만 쓴다)")
        if not 0.25 <= float(gc.get("speaking_rate", 1.0)) <= 4.0:
            raise ConfigError("engines.gcloud.speaking_rate 는 0.25~4.0")
    cfg["engines"] = eng

    sp = cfg.get("speaker_perturb") or {"method": "speed", "speed_range": [0.9, 1.1]}
    if sp.get("method") != "speed":
        raise ConfigError(f"speaker_perturb.method 는 'speed' 만 지원한다: {sp.get('method')!r} "
                          f"(위상 보코더 방식은 인식기 일치도를 크게 떨어뜨려 뺐다, docs/model-v2-synth.md §9)")
    rng_ = sp.get("speed_range")
    if not (isinstance(rng_, list) and len(rng_) == 2 and 0.5 <= rng_[0] <= rng_[1] <= 1.5):
        raise ConfigError(f"speaker_perturb.speed_range 는 [최소, 최대] (0.5~1.5): {rng_!r}")
    cfg["speaker_perturb"] = {"method": "speed", "speed_range": [float(rng_[0]), float(rng_[1])]}

    flt = cfg.get("filter") or {}
    flt["min_agreement"] = float(flt.get("min_agreement", 0.7))
    flt["drop_concealed"] = bool(flt.get("drop_concealed", True))
    flt.setdefault("l1_merge", M.DEFAULT_L1_MERGE)
    if flt["min_agreement"] > 1:
        raise ConfigError("filter.min_agreement 는 1 이하")
    cfg["filter"] = flt
    cfg["type_weights_from_stats"] = bool(cfg.get("type_weights_from_stats", True))
    cfg.setdefault("confusion_stats", None)
    return cfg, warns


def load_config(path=None):
    path = Path(path or DEFAULT_CONFIG)
    with open(path, encoding="utf-8") as f:
        return validate_config(json.load(f))


def load_confusion(path_or_obj):
    """혼동 통계 JSON (mispron_confusion_v1) → {"onset","vowel","coda": {기대: {실제: 횟수}}, "source"}.

    행 = 기대 자모, 열 = 실제 자모, "" = 없음. 대각(맞게 낸 횟수)을 넣으면 조건부 오류율
    P(실제 | 기대)로 뽑는다. 형식 전문: docs/model-v2-synth.md §4-2.
    """
    if isinstance(path_or_obj, (str, Path)):
        with open(path_or_obj, encoding="utf-8") as f:
            obj = json.load(f)
    else:
        obj = path_or_obj
    if obj.get("format") != CONFUSION_FORMAT:
        raise ConfigError(f"혼동 통계 format 이 {CONFUSION_FORMAT!r} 가 아님: {obj.get('format')!r}")
    allowed = {"onset": set(ONSETS) | {""}, "vowel": set(JUNGSUNG), "coda": set(CODAS) | {""}}
    out = {"source": obj.get("source", "")}
    for slot in ("onset", "vowel", "coda"):
        table = {}
        for x, row in (obj.get(slot) or {}).items():
            x = "" if (slot == "onset" and x == "ㅇ") else x
            if x not in allowed[slot]:
                raise ConfigError(f"혼동 통계 {slot}: 기대 자모 {x!r} 를 쓸 수 없다")
            r = table.setdefault(x, {})
            for y, n in row.items():
                y = "" if (slot == "onset" and y == "ㅇ") else y
                if y not in allowed[slot]:
                    raise ConfigError(f"혼동 통계 {slot}.{x}: 실제 자모 {y!r} 를 쓸 수 없다")
                if float(n) < 0:
                    raise ConfigError(f"혼동 통계 {slot}.{x}.{y}: 음수 횟수")
                r[y] = r.get(y, 0.0) + float(n)
        out[slot] = table
    if not any(out[s] for s in ("onset", "vowel", "coda")):
        raise ConfigError("혼동 통계가 비었다")
    return out


def cond_row(table, x):
    """P(실제 | 기대=x) 사전. 행 합(대각 포함)으로 나눈다."""
    row = table.get(x) or {}
    tot = sum(row.values())
    return {y: n / tot for y, n in row.items()} if tot > 0 else {}


def stats_type_mass(stats):
    """혼동 통계에서 유형별 오류 횟수 합 (자모 유형만)."""
    mass = Counter()
    for slot in ("onset", "vowel", "coda"):
        for x, row in stats.get(slot, {}).items():
            for y, n in row.items():
                if y == x:
                    continue
                if slot == "vowel":
                    if x and y:
                        mass["vowel_sub"] += n
                elif x and y:
                    mass["consonant_sub"] += n
                else:
                    mass["drop_add"] += n
    return mass


def effective_type_weights(cfg, stats=None, override=None):
    """유형 가중치. 혼동 통계가 있고 type_weights_from_stats 면 자모 유형 3개의 비율을 통계로 바꾼다
    (세 유형의 가중치 합은 설정값 그대로 둔다. 끊어 읽기·무의미 음절열은 설정값)."""
    if override is not None:
        return {t: float(override.get(t, 0.0)) for t in TYPES}
    w = dict(cfg["type_weights"])
    if stats and cfg.get("type_weights_from_stats", True):
        mass = stats_type_mass(stats)
        tot_mass = sum(mass[t] for t in JAMO_TYPES)
        tot_cfg = sum(w[t] for t in JAMO_TYPES)
        if tot_mass > 0:
            for t in JAMO_TYPES:
                w[t] = tot_cfg * mass[t] / tot_mass
    return w


# ────────────────────────────────────────────
# 2. 교란기
# ────────────────────────────────────────────
class PerturbContext:
    """교란에 필요한 설정·G2P·혼동 통계·어휘 bigram 을 묶는다. G2P 결과는 어절 단위로 캐시한다.

    g2p: korean_g2p_nomecab.load_g2p() 가 주는 어절 단위 G2P (호출 g2p(text, descriptive=True)).
    """

    def __init__(self, cfg, g2p, stats=None, lexicon_bigrams=frozenset()):
        self.cfg = cfg
        self.g2p = g2p
        self.stats = stats
        self.lexicon = lexicon_bigrams
        self.type_weights = effective_type_weights(cfg, stats)
        self._cache = {}

    def g2p_tok(self, tok):
        if tok not in self._cache:
            self._cache[tok] = norm_space(self.g2p(tok, descriptive=True))
        return self._cache[tok]

    def canonical(self, transcript):
        return " ".join(self.g2p_tok(t) for t in norm_space(transcript).split())

    def fixed(self, text):
        """G2P 를 다시 적용해도 변하지 않으면 True (어절마다 확인)."""
        return all(self.g2p_tok(t) == t for t in norm_space(text).split())


def new_tally():
    """유형별 시도·폐기 횟수. tally[유형][항목], tally["_sent"][문장 단위 사유]."""
    return defaultdict(Counter)


def _neighbors(groups, x):
    out = []
    for g in groups:
        if x in g:
            out += [y for y in g if y != x and y not in out]
    return out


def classify_consonant(cs_cfg, slot, x, y):
    """자음 대치 x→y 의 세부 유형(설정의 묶음 기준). 어느 묶음에도 없으면 'other'."""
    for sub, groups in (cs_cfg.get(slot) or {}).items():
        if any(x in g and y in g for g in groups):
            return sub
    return "other"


def _sites(tokens, allowed_w, locked):
    out, g = [], 0
    for w, tok in enumerate(tokens):
        for c, ch in enumerate(tok):
            if is_syl(ch):
                if (allowed_w is None or w in allowed_w) and g not in locked:
                    out.append((w, c, g, ch))
                g += 1
    return out


def _jamo_candidates(typ, sites, ctx):
    """자모 교란 후보 목록. 규칙표(설정) 또는 혼동 통계에서 만든다."""
    cfg, stats = ctx.cfg, ctx.stats
    out = []

    def add(w, c, g, slot, x, y, subtype, wt):
        out.append({"w": w, "c": c, "g": g, "slot": slot, "frm": x, "to": y,
                    "subtype": subtype, "wt": wt})

    for w, c, g, ch in sites:
        if typ == "consonant_sub":
            cs = cfg["consonant_sub"]
            for slot in ("onset", "coda"):
                x = slot_value(ch, slot)
                if not x:
                    continue
                if stats:
                    for y, p in cond_row(stats[slot], x).items():
                        if y and y != x and p > 0:
                            add(w, c, g, slot, x, y, classify_consonant(cs, slot, x, y), p)
                else:
                    for sub, groups in cs[slot].items():
                        for y in _neighbors(groups, x):
                            add(w, c, g, slot, x, y, sub, 1.0)
        elif typ == "vowel_sub":
            x = slot_value(ch, "vowel")
            if stats:
                for y, p in cond_row(stats["vowel"], x).items():
                    if y and y != x and p > 0:
                        add(w, c, g, "vowel", x, y, "vowel", p)
            else:
                for y in cfg["vowel_sub"]["neighbors"].get(x, []):
                    add(w, c, g, "vowel", x, y, "vowel", 1.0)
        elif typ == "drop_add":
            da = cfg["drop_add"]
            for slot in ("onset", "coda"):
                x = slot_value(ch, slot)
                if x:
                    sub = f"{slot}_drop"
                    if stats:
                        p = cond_row(stats[slot], x).get("", 0.0)
                        if p > 0:
                            add(w, c, g, slot, x, "", sub, p)
                    else:
                        add(w, c, g, slot, x, "", sub, 1.0)
                else:
                    sub = f"{slot}_add"
                    if stats:
                        for y, p in cond_row(stats[slot], "").items():
                            if y and p > 0:
                                add(w, c, g, slot, "", y, sub, p)
                    else:
                        for y in da[f"{slot}_add_inventory"]:
                            add(w, c, g, slot, "", y, sub, 1.0)
    return out


def _levels(typ, ctx):
    """후보를 고르는 단계(세부 유형 → 자리 → 후보). 혼동 통계를 쓰면 단계 없이 통계 가중치로."""
    if ctx.stats:
        return ()
    if typ == "consonant_sub":
        cs = ctx.cfg["consonant_sub"]
        return (("subtype", cs["subtype_weights"]), ("slot", cs["slot_weights"]))
    if typ == "drop_add":
        return (("subtype", ctx.cfg["drop_add"]["subtype_weights"]),)
    return ()


def _pick(rng, cands, levels=()):
    for key, weights in levels:
        groups = {}
        for cd in cands:
            groups.setdefault(cd[key], []).append(cd)
        keys = sorted(groups)
        ws = [float(weights.get(k, 0.0)) for k in keys]
        if sum(ws) <= 0:
            return None
        cands = groups[rng.choices(keys, weights=ws)[0]]
    ws = [cd.get("wt", 1.0) for cd in cands]
    if not cands or sum(ws) <= 0:
        return None
    return rng.choices(cands, weights=ws)[0]


def lexicon_bigrams(texts):
    """어휘 목록(문장·단어) → 음절 bigram 집합. 무의미 음절열 검사용."""
    bg = set()
    for t in texts:
        for tok in (t or "").split():
            c = core(tok)
            for i in range(len(c) - 1):
                bg.add(c[i:i + 2])
    return bg


def has_lexicon_bigram(s, bigrams):
    return any(s[i:i + 2] in bigrams for i in range(len(s) - 1))


def make_nonsense(rng, n, ctx, pre="", suf="", avoid=frozenset(), exclude=None, tally=None):
    """음절 n 개의 무의미 음절열. 어휘 bigram·G2P 고정점·avoid(분리 규칙)를 통과하고 exclude(원래 어절)와
    다른 것만. 실패하면 None. tally 의 nonsense.tried 는 뽑아 본 음절열 수다."""
    ns = ctx.cfg["nonsense"]
    codas = ns.get("codas") or []
    for _ in range(int(ns["max_tries"])):
        syls = []
        for _i in range(n):
            jong = rng.choice(codas) if (codas and rng.random() < float(ns["coda_prob"])) else ""
            syls.append(compose(rng.choice(ns["onsets"]), rng.choice(ns["vowels"]), jong or None))
        s = "".join(syls)
        if s == exclude:
            continue
        if tally is not None:
            tally["nonsense"]["tried"] += 1
        if has_lexicon_bigram(s, ctx.lexicon):
            if tally is not None:
                tally["nonsense"]["lexicon_reject"] += 1
            continue
        if not ctx.fixed(pre + s + suf):
            if tally is not None:
                tally["nonsense"]["g2p_reject"] += 1
            continue
        if s in avoid:
            if tally is not None:
                tally["nonsense"]["split_reject"] += 1
            continue
        return s
    return None


def segment_label(transcript_tok, ctx):
    """끊어 읽기: 어절을 음절마다 따로 G2P → (라벨 어절, 합성 단위 목록). 불가하면 None."""
    parts = split_core(transcript_tok)
    if not parts:
        return None
    pre, cr, suf = parts
    if len(cr) < 2:
        return None
    syls = [ctx.g2p_tok(ch) for ch in cr]
    if any(len(s) != 1 or not is_syl(s) for s in syls):
        return None
    units = [s for s in syls]
    units[0] = pre + units[0]
    units[-1] = units[-1] + suf
    return pre + "".join(syls) + suf, units


def perturb_utterance(canonical, transcript, n_errors, ctx, rng, tally,
                      allowed_w=None, forbidden_cores=frozenset(), type_weights=None):
    """기대 발음 canonical 에 교란 n_errors 개를 심는다.

    allowed_w:       교란을 심을 수 있는 어절 번호 집합 (None = 전부). 시험용은 학습 쪽에 나오지 않는 어절만.
    forbidden_cores: 교란 후 어절(한글 부분)이 이 집합에 있으면 다시 뽑는다 (분리 규칙).
    반환: (label, records, tts_units) 또는 None(배치 실패).
    """
    tokens = norm_space(canonical).split()
    ttoks = norm_space(transcript).split()
    if len(tokens) != len(ttoks):
        tally["_sent"]["eojeol_count_mismatch"] += 1
        return None
    idx = syl_index(tokens)
    gap = ctx.cfg["min_gap_syllables"]
    max_tries = ctx.cfg["max_tries_per_error"]
    weights = type_weights or ctx.type_weights
    records, locked, seg_units = [], set(), {}

    def lock_range(gs):
        for g0 in gs:
            for d in range(-gap, gap + 1):
                locked.add(g0 + d)

    def w_syls(w):
        return [idx[(w, c)] for c in range(len(tokens[w])) if (w, c) in idx]

    for _k in range(n_errors):
        avail = {t: wt for t, wt in weights.items() if wt > 0}
        placed = False
        while avail and not placed:
            keys = sorted(avail)
            typ = rng.choices(keys, weights=[avail[k] for k in keys])[0]
            res = None
            had_cands = False
            if typ in JAMO_TYPES:
                sites = _sites(tokens, allowed_w, locked)
                cands = _jamo_candidates(typ, sites, ctx)
                had_cands = bool(cands)
                if not cands:
                    tally[typ]["no_candidate"] += 1
                else:
                    levels = _levels(typ, ctx)
                    for _t in range(max_tries):
                        cd = _pick(rng, cands, levels)
                        if cd is None:
                            break
                        cands = [x for x in cands if x is not cd]
                        tally[typ]["tried"] += 1
                        tok = tokens[cd["w"]]
                        old = tok[cd["c"]]
                        new = edit_syllable(old, cd["slot"], cd["to"])
                        new_tok = tok[:cd["c"]] + new + tok[cd["c"] + 1:]
                        if not ctx.fixed(new_tok):
                            tally[typ]["g2p_reject"] += 1
                            continue
                        if core(new_tok) in forbidden_cores:
                            tally[typ]["split_reject"] += 1
                            continue
                        res = (cd["w"], new_tok, {
                            "type": typ, "subtype": cd["subtype"], "slot": cd["slot"],
                            "eojeol": cd["w"], "char": cd["c"], "syl": cd["g"],
                            "from": cd["frm"], "to": cd["to"], "c_syl": old, "r_syl": new},
                            [cd["g"]], None)
                        break
            else:
                cand_w = [w for w in range(len(tokens))
                          if (allowed_w is None or w in allowed_w)
                          and w_syls(w) and not any(g in locked for g in w_syls(w))]
                rng.shuffle(cand_w)
                found_any = False
                tries = 0
                for w in cand_w:
                    if tries >= max_tries:
                        break
                    parts = split_core(tokens[w])
                    if not parts:
                        continue
                    pre, cr, suf = parts
                    if typ == "segmented":
                        seg = segment_label(ttoks[w], ctx)
                        if not seg:
                            continue
                        new_tok, units = seg
                        if core(new_tok) == cr or len(core(new_tok)) != len(cr):
                            continue
                        found_any = True
                        tries += 1
                        tally[typ]["tried"] += 1
                        if not all(ctx.fixed(u) for u in units):
                            tally[typ]["g2p_reject"] += 1
                            continue
                        if core(new_tok) in forbidden_cores:
                            tally[typ]["split_reject"] += 1
                            continue
                        res = (w, new_tok, {"type": typ, "subtype": "segmented", "eojeol": w,
                                            "from": cr, "to": core(new_tok), "units": units},
                               w_syls(w), units)
                        break
                    else:                                   # nonsense
                        ns = ctx.cfg["nonsense"]
                        if not int(ns["min_syllables"]) <= len(cr) <= int(ns["max_syllables"]):
                            continue
                        found_any = True
                        tries += 1
                        s = make_nonsense(rng, len(cr), ctx, pre, suf, avoid=forbidden_cores,
                                          exclude=cr, tally=tally)
                        if s is None:
                            continue
                        res = (w, pre + s + suf, {"type": typ, "subtype": "nonsense", "eojeol": w,
                                                  "from": cr, "to": s}, w_syls(w), None)
                        break
                had_cands = found_any
                if not found_any:
                    tally[typ]["no_candidate"] += 1
            if res is None:
                if had_cands:                  # 후보는 있었으나 모두 G2P·분리 규칙·어휘 검사에서 걸림
                    tally[typ]["exhausted"] += 1
                del avail[typ]                 # 이 오류 자리에서는 다른 유형으로 다시 뽑는다
                continue
            w, new_tok, rec, gs, units = res
            tokens[w] = new_tok
            records.append(rec)
            lock_range(gs)
            if units is not None:
                seg_units[w] = units
            tally[typ]["placed"] += 1
            placed = True
        if not placed:
            tally["_sent"]["placement_failed"] += 1
            return None

    label = " ".join(tokens)
    records.sort(key=lambda r: (r["eojeol"], r.get("char", -1)))
    return label, records, tts_units(tokens, seg_units)


def tts_units(label_tokens, seg_units):
    """합성 단위. 끊어 읽기 어절은 음절마다 따로, 나머지는 이어진 어절끼리 한 단위.
    group = 끊어 읽은 어절 번호(같은 group 사이에는 음절 간 무음, 그 밖은 이음 무음)."""
    units, buf = [], []
    for w, tok in enumerate(label_tokens):
        if w in seg_units:
            if buf:
                units.append({"text": " ".join(buf), "group": None})
                buf = []
            for s in seg_units[w]:
                units.append({"text": s, "group": w})
        else:
            buf.append(tok)
    if buf:
        units.append({"text": " ".join(buf), "group": None})
    return units


# ────────────────────────────────────────────
# 3. 기록 ↔ 글자열 일치
# ────────────────────────────────────────────
def apply_records(canonical, records):
    """기대 발음에 기록을 적용해 라벨을 다시 만든다. 기록이 글자열과 맞지 않으면 ValueError."""
    tokens = norm_space(canonical).split()
    for r in records:
        w = r["eojeol"]
        if not 0 <= w < len(tokens):
            raise ValueError(f"어절 번호 범위 밖: {r}")
        if r["type"] in EOJEOL_TYPES:
            parts = split_core(tokens[w])
            if not parts or parts[1] != r["from"]:
                raise ValueError(f"어절 기록의 from 이 기대 발음과 다름: {r} / {tokens[w]!r}")
            if len(r["to"]) != len(r["from"]):
                raise ValueError(f"어절 기록의 음절 수가 바뀜: {r}")
            tokens[w] = parts[0] + r["to"] + parts[2]
        else:
            tok, c = tokens[w], r["char"]
            if not 0 <= c < len(tok):
                raise ValueError(f"글자 번호 범위 밖: {r}")
            ch = tok[c]
            if ch != r["c_syl"] or slot_value(ch, r["slot"]) != r["from"]:
                raise ValueError(f"자모 기록의 from 이 기대 발음과 다름: {r} / {ch!r}")
            new = edit_syllable(ch, r["slot"], r["to"])
            if new != r["r_syl"]:
                raise ValueError(f"자모 기록의 r_syl 이 적용 결과와 다름: {r} / {new!r}")
            tokens[w] = tok[:c] + new + tok[c + 1:]
    return " ".join(tokens)


def verify_records(canonical, label, records):
    """기록과 글자열이 맞는지. 문제 목록(빈 리스트면 일치)."""
    probs = []
    try:
        rebuilt = apply_records(canonical, records)
    except ValueError as e:
        return [str(e)]
    if rebuilt != norm_space(label):
        probs.append(f"기록을 적용한 결과 {rebuilt!r} ≠ 라벨 {label!r}")
    ct, lt = norm_space(canonical).split(), norm_space(label).split()
    if len(ct) != len(lt) or any(len(a) != len(b) for a, b in zip(ct, lt)):
        probs.append("어절 수 또는 어절 길이가 다름")
        return probs
    idx = syl_index(ct)
    diff = {(w, c) for w, (a, b) in enumerate(zip(ct, lt)) for c, (x, y) in enumerate(zip(a, b))
            if x != y}
    covered = set()
    for r in records:
        w = r["eojeol"]
        if r["type"] in EOJEOL_TYPES:
            pos = {(w, c) for c in range(len(ct[w]))}
            if not pos & diff:
                probs.append(f"어절 기록 자리에 바뀐 글자가 없음: {r}")
            covered |= pos
        else:
            p = (w, r["char"])
            if p not in diff:
                probs.append(f"자모 기록 자리 {p} 가 바뀌지 않음: {r}")
            if idx.get(p) != r.get("syl"):
                probs.append(f"syl 번호 불일치: 기록 {r.get('syl')} / 실제 {idx.get(p)}")
            covered.add(p)
    extra = diff - covered
    if extra:
        probs.append(f"기록에 없는 자리가 바뀜: {sorted(extra)}")
    keys = [(r["eojeol"], r.get("char")) for r in records]
    if len(keys) != len(set(keys)):
        probs.append("같은 자리에 기록이 둘 이상")
    return probs


def site_cores(row):
    """교란이 심긴 어절의 (기대 발음 한글 부분, 라벨 한글 부분) 목록."""
    ct, lt = norm_space(row["canonical"]).split(), norm_space(row["label"]).split()
    out = []
    for r in row.get("perturbations") or []:
        w = r["eojeol"]
        out.append((core(ct[w]), core(lt[w])))
    return out


def describe_records(canonical, records):
    """사람용 설명: "2번째 어절 '가치'→'가티' (초성 ㅊ→ㅌ, 자음 대치/manner)"."""
    ct = norm_space(canonical).split()
    try:
        lt = norm_space(apply_records(canonical, records)).split()
    except ValueError:
        lt = ct
    slot_ko = {"onset": "초성", "vowel": "중성", "coda": "종성"}
    out = []
    for r in records:
        w = r["eojeol"]
        head = f"{w + 1}번째 어절 '{core(ct[w])}'→'{core(lt[w])}'"
        if r["type"] in EOJEOL_TYPES:
            out.append(f"{head} ({TYPE_KO[r['type']]})")
        else:
            out.append(f"{head} ({slot_ko[r['slot']]} {r['from'] or '∅'}→{r['to'] or '∅'}, "
                       f"{TYPE_KO[r['type']]}/{r['subtype']})")
    return "; ".join(out)


# ────────────────────────────────────────────
# 4. 문장 풀·분리 규칙
# ────────────────────────────────────────────
def split_carriers(common, by_cat, pair, test_ratio=0.5, seed=42):
    """carrier 문형을 학습/시험으로 나눈다. 같은 문형은 카테고리가 달라도 한쪽에만 간다.
    반환: (train_pools, test_pools), 각 {"common", "by_cat", "pair"} — loanword_corpus.generate_sentences 의 carriers."""
    rng = random.Random(seed)

    def halves(items):
        items = sorted(set(items))
        rng.shuffle(items)
        if len(items) < 2:
            raise ConfigError(f"carrier 문형이 2개 미만이라 나눌 수 없다: {items}")
        k = min(max(int(round(len(items) * test_ratio)), 1), len(items) - 1)
        return set(items[k:]), set(items[:k])

    c_tr, c_te = halves(common)
    cat_only = {t for ts in by_cat.values() for t in ts} - set(common)
    k_tr, k_te = halves(cat_only)
    p_tr, p_te = halves(pair)

    def pools(cs, ks, ps):
        return {"common": [t for t in common if t in cs],
                "by_cat": {cat: [t for t in ts if t in ks] for cat, ts in by_cat.items()},
                "pair": [t for t in pair if t in ps]}
    return pools(c_tr, k_tr, p_tr), pools(c_te, k_te, p_te)


def universe_sentences(words, carriers, render):
    """words × carriers 로 만들 수 있는 모든 문장 (학습 쪽 어절 전체를 구하는 데 쓴다)."""
    out = []
    for cat, ws in words.items():
        pool = list(carriers["common"]) + list(carriers["by_cat"].get(cat, []))
        for w in ws:
            out += [render(t, {"w": w}) for t in pool]
        if len(ws) >= 2:
            for a, b in permutations(ws, 2):
                out += [render(t, {"a": a, "b": b}) for t in carriers["pair"]]
    return out


def eojeol_cores(texts, ctx=None):
    """문장들의 어절 한글 부분 집합 (ctx 가 있으면 G2P 형도 넣는다)."""
    out = set()
    for t in texts:
        for tok in norm_space(t).split():
            out.add(core(tok))
            if ctx is not None:
                out.add(core(ctx.g2p_tok(tok)))
    out.discard("")
    return out


def word_parts(words, ctx=None, min_len=2):
    """슬롯 단어(여러 어절일 수 있음)의 어절 한글 부분 중 min_len 음절 이상 (G2P 형 포함)."""
    out = set()
    for w in words:
        for tok in norm_space(w).split():
            for f in ([tok, ctx.g2p_tok(tok)] if ctx is not None else [tok]):
                c = core(f)
                if len(c) >= min_len:
                    out.add(c)
    return out


def eligible_eojeols(transcript, canonical, train_cores, train_parts):
    """시험 문장에서 교란을 심을 수 있는 어절: 학습 쪽 어절(정서법·발음형)과 같지 않고,
    학습 단어를 부분 문자열로도 품지 않은 어절."""
    tt, ct = norm_space(transcript).split(), norm_space(canonical).split()
    ok = set()
    for w, (t, c) in enumerate(zip(tt, ct)):
        tc, cc = core(t), core(c)
        if not cc or tc in train_cores or cc in train_cores:
            continue
        if any(p in tc or p in cc for p in train_parts):
            continue
        ok.add(w)
    return ok


ENGINE_LICENSES = {
    "melo": {"license": "MIT", "train_ok": True,
             "why": "myshell-ai/MeloTTS-Korean, MIT"},
    "gtts": {"license": "명시적 라이선스 없음", "train_ok": False,
             "why": "translate.google.com 비공식 엔드포인트라 출력물 이용 근거가 없다"},
    "mms": {"license": "CC BY-NC 4.0", "train_ok": False,
            "why": "facebook/mms-tts-kor 비상업 — 합성음으로 학습하면 모델이 NC 에 묶인다"},
    "gcloud": {"license": "Google Cloud 서비스 약관(유료 API)", "train_ok": True,
               "why": "Google Cloud Text-to-Speech. 상업 이용 가능한 유료 API 로 분류(docs/datasets-and-licenses.md). "
                      "약관 원문 확인 전. v2 에서는 평가용(T2)으로 쓴다"},
    "xtts": {"license": "CPML (비상업)", "train_ok": False,
             "why": "Coqui XTTS-v2 비상업 라이선스"},
}


def validate_engines(train_engines, eval_engines, need_train=True, need_eval=True):
    """학습용·평가용 TTS 엔진 규칙. 위반이면 EngineRuleError (메시지에 사유 전부).

    - 학습용은 상업 이용 가능한 등록 엔진만 (gtts·mms·xtts 금지, docs/datasets-and-licenses.md)
    - 학습용과 평가용은 겹치지 않는다 (계획서 §2: T2 는 TTS 엔진 단위로 배타)
    """
    errs = []
    train_engines, eval_engines = list(train_engines or []), list(eval_engines or [])
    if need_train and not train_engines:
        errs.append("학습용 TTS 엔진이 없다 (--train_engines)")
    if need_eval and not eval_engines:
        errs.append("평가용 TTS 엔진이 없다 (--eval_engines)")
    for e in train_engines:
        info = ENGINE_LICENSES.get(e)
        if info is None:
            errs.append(f"학습용 엔진 {e!r} 는 등록되지 않았다 — 라이선스를 확인해 "
                        f"docs/datasets-and-licenses.md 와 mispron_synth.ENGINE_LICENSES 에 먼저 적는다")
        elif not info["train_ok"]:
            errs.append(f"학습용 엔진 {e!r} 는 학습에 쓸 수 없다: {info['license']} — {info['why']} "
                        f"(docs/datasets-and-licenses.md)")
    for e in eval_engines:
        if e not in ENGINE_LICENSES:
            errs.append(f"평가용 엔진 {e!r} 는 등록되지 않았다 (mispron_synth.ENGINE_LICENSES)")
    both = sorted(set(train_engines) & set(eval_engines))
    if both:
        errs.append(f"학습용과 평가용 엔진이 겹친다: {both} — T2 는 학습에 쓰지 않은 엔진으로만 만든다")
    if errs:
        raise EngineRuleError("\n".join(errs))


def check_split(train_rows, test_rows, check_engines=True):
    """학습(B2)·시험(T2) 행이 분리 규칙을 지키는지 확인한다. 위반이면 SplitRuleError.

    1) 엔진: 학습 행 엔진은 학습 가능, 학습·시험 엔진 집합이 겹치지 않음
    2) 시험 행: 교란 정확히 1개
    3) 문장: 정서법 문장(한글만)과 라벨이 두 쪽에 함께 나오지 않음
    4) 단어: 슬롯 단어(words)가 겹치지 않음
    5) 교란 어절: 시험 교란 어절(기대 발음·라벨 한글 부분)이 학습 행의 어떤 어절에도 없음,
       학습 단어(2음절 이상 어절)를 부분 문자열로도 품지 않음
    반환: 확인 항목별 개수 사전.
    """
    v = []
    if check_engines:
        tr_e = sorted({r.get("tts_engine") for r in train_rows})
        te_e = sorted({r.get("tts_engine") for r in test_rows})
        try:
            validate_engines(tr_e, te_e, need_train=bool(train_rows), need_eval=bool(test_rows))
        except EngineRuleError as e:
            v.append(str(e))
    for r in test_rows:
        if r.get("n_errors") != 1 or len(r.get("perturbations") or []) != 1:
            v.append(f"시험 행 {r.get('id')}: 교란이 1개가 아님 (n_errors={r.get('n_errors')})")

    def skey(s):
        return "".join(M.hangul_syllables(s))
    tr_sent = {skey(r["transcript"]) for r in train_rows} | {skey(r["label"]) for r in train_rows}
    for r in test_rows:
        for f in ("transcript", "label"):
            if skey(r[f]) in tr_sent:
                v.append(f"시험 행 {r.get('id')}: {f} {r[f]!r} 가 학습 쪽에도 있음")

    tr_words = {w for r in train_rows for w in r.get("words") or []}
    te_words = {w for r in test_rows for w in r.get("words") or []}
    for w in sorted(tr_words & te_words):
        v.append(f"단어 {w!r} 가 학습·시험 양쪽에 있음")

    tr_cores = set()
    for r in train_rows:
        for f in ("transcript", "canonical", "label"):
            tr_cores |= {core(t) for t in norm_space(r[f]).split()}
    tr_cores.discard("")
    parts = word_parts(tr_words)
    n_sites = 0
    for r in test_rows:
        for cc, lc in site_cores(r):
            n_sites += 1
            for x in (cc, lc):
                if x in tr_cores:
                    v.append(f"시험 행 {r.get('id')}: 교란 어절 {x!r} 가 학습 쪽 어절에 있음")
                hit = [p for p in parts if p in x]
                if hit:
                    v.append(f"시험 행 {r.get('id')}: 교란 어절 {x!r} 가 학습 단어 {hit[0]!r} 를 품음")
    if v:
        head = f"분리 규칙 위반 {len(v)}건"
        raise SplitRuleError(head + ":\n" + "\n".join(v[:30]) + ("\n…" if len(v) > 30 else ""))
    return {"train_rows": len(train_rows), "test_rows": len(test_rows),
            "train_words": len(tr_words), "test_words": len(te_words),
            "test_sites": n_sites, "train_eojeol_forms": len(tr_cores)}


# ────────────────────────────────────────────
# 5. 문장 하나의 텍스트 계획
# ────────────────────────────────────────────
def sample_speed(rng, cfg):
    """화자 섭동 속도 배율 (설정 speaker_perturb.speed_range 에서 균등). 1 보다 크면 빠르고 높아진다."""
    lo, hi = cfg["speaker_perturb"]["speed_range"]
    return round(rng.uniform(lo, hi), 4)


def choose_n_errors(rng, dist):
    keys = sorted(dist)
    return rng.choices(keys, weights=[dist[k] for k in keys])[0]


def plan_sentence(transcript, words, n_errors, ctx, rng, tally, allowed_w=None,
                  forbidden_cores=frozenset(), type_weights=None):
    """정서법 문장 → 텍스트 계획 {transcript, canonical, label, perturbations, n_errors, words, tts_units}.
    기대 발음이 G2P 고정점이 아니거나 교란을 못 심으면 None (사유는 tally["_sent"])."""
    transcript = norm_space(transcript)
    canonical = ctx.canonical(transcript)
    if not M.hangul_syllables(canonical):
        tally["_sent"]["no_hangul"] += 1
        return None
    if not ctx.fixed(canonical):
        tally["_sent"]["canonical_not_fixed"] += 1
        return None
    if allowed_w is not None and n_errors > 0 and not allowed_w:
        tally["_sent"]["no_eligible_eojeol"] += 1
        return None
    res = perturb_utterance(canonical, transcript, n_errors, ctx, rng, tally,
                            allowed_w=allowed_w, forbidden_cores=forbidden_cores,
                            type_weights=type_weights)
    if res is None:
        return None
    label, records, units = res
    probs = verify_records(canonical, label, records)
    if probs:                                   # 교란기 버그 — 조용히 넘기지 않는다
        raise AssertionError(f"교란 기록 불일치 {transcript!r}: {probs}")
    return {"transcript": transcript, "canonical": canonical, "label": label,
            "perturbations": records, "n_errors": len(records), "words": list(words),
            "tts_units": units}


def _skey(s):
    return "".join(M.hangul_syllables(s))


def build_text_plan(ctx, make=("train", "test"), seed=42, n_train=300, n_test=300,
                    train_variants=1, per_word_train=3, per_word_test=6, pair_ratio=0.15,
                    carrier_test_ratio=0.5, carrier_split=None, t2_rows=None):
    """텍스트 단계 전체: 문장 풀 → 교란 계획 (합성 전).

    문장: loanword_corpus. 학습은 WORDS, 시험은 HELDOUT_WORDS(서로 배타), carrier 문형도 split_carriers 로 나눈다.
    시험(T2)을 먼저 만든다. 시험 교란은 학습 쪽에 나올 수 있는 어절(WORDS × 학습 문형 전체의 정서법·발음형)
    밖에만 심고, 바꾼 어절도 그 집합에 없어야 한다. 학습(B2)은 시험 문장·단어·교란 어절과 겹치는 문장을 빼고,
    교란 결과가 시험 교란 어절이 되면 다시 뽑는다. t2_rows 를 주면(B2 만 다시 만들 때) 그 T2 를 기준으로 한다.

    반환: {"items": [...], "tally": {"train","test"}, "carrier_split": {...}, "info": {...}}
    n_train·n_test 는 시도할 문장 수(0 = 전부). 최종 개수는 교란 배치·합성 필터 뒤에 줄어든다.
    """
    import loanword_corpus as LC
    LC.assert_heldout_disjoint()
    if carrier_split is None:
        tr_pools, te_pools = split_carriers(LC.CARRIERS_COMMON, LC.CARRIERS_BY_CAT, LC.CARRIERS_PAIR,
                                            carrier_test_ratio, seed)
    else:
        tr_pools, te_pools = carrier_split["train"], carrier_split["test"]
    train_cores = eojeol_cores(universe_sentences(LC.WORDS, tr_pools, LC.render), ctx)
    train_parts = word_parts(LC.all_words(), ctx)
    tallies = {"train": new_tally(), "test": new_tally()}
    items, info = [], {"train_universe_eojeols": len(train_cores)}

    test_ref = list(t2_rows or [])
    if "test" in make:
        src = LC.generate_sentences(per_word=per_word_test, pair_ratio=pair_ratio, seed=seed + 1,
                                    words=LC.HELDOUT_WORDS, carriers=te_pools, with_words=True)
        info["test_pool"] = len(src)
        src = src[:n_test] if n_test else src
        tl = tallies["test"]
        for i, (sent, words) in enumerate(src):
            tl["_sent"]["attempted"] += 1
            rng = item_rng(seed, "test", i)
            n = choose_n_errors(rng, ctx.cfg["n_errors"]["test"])
            allowed = eligible_eojeols(sent, ctx.canonical(sent), train_cores, train_parts)
            p = plan_sentence(sent, words, n, ctx, rng, tl, allowed_w=allowed,
                              forbidden_cores=train_cores)
            if p:
                p.update(id=f"t2_{i:05d}", split="test", sent_idx=i)
                items.append(p)
                tl["_sent"]["planned"] += 1
        test_ref = [it for it in items if it["split"] == "test"]

    if "train" in make:
        t_words = {w for r in test_ref for w in r.get("words") or []}
        t_sents = {_skey(r["transcript"]) for r in test_ref} | {_skey(r["label"]) for r in test_ref}
        t_sites = {x for r in test_ref for pair in site_cores(r) for x in pair}
        src = LC.generate_sentences(per_word=per_word_train, pair_ratio=pair_ratio, seed=seed,
                                    words=LC.WORDS, carriers=tr_pools, with_words=True)
        info["train_pool"] = len(src)
        tl = tallies["train"]
        kept_src = []
        for sent, words in src:
            cores = eojeol_cores([sent], ctx)
            parts = word_parts(words, ctx)
            if (set(words) & t_words or _skey(sent) in t_sents or cores & t_sites
                    or any(p in x for p in parts for x in t_sites)):
                tl["_sent"]["split_conflict"] += 1
                continue
            kept_src.append((sent, words))
        kept_src = kept_src[:n_train] if n_train else kept_src
        for i, (sent, words) in enumerate(kept_src):
            seen = set()
            for v in range(max(1, train_variants)):
                tl["_sent"]["attempted"] += 1
                rng = item_rng(seed, "train", i, v)
                n = choose_n_errors(rng, ctx.cfg["n_errors"]["train"])
                p = plan_sentence(sent, words, n, ctx, rng, tl, forbidden_cores=t_sites)
                if not p:
                    continue
                if p["label"] in seen:
                    tl["_sent"]["duplicate_variant"] += 1
                    continue
                seen.add(p["label"])
                p.update(id=f"b2_{i:05d}_{v}", split="train", sent_idx=i)
                items.append(p)
                tl["_sent"]["planned"] += 1
    return {"items": items, "tally": tallies, "info": info,
            "carrier_split": {"train": tr_pools, "test": te_pools}}


# ────────────────────────────────────────────
# 6. 인식기 판정·집계
# ────────────────────────────────────────────
def judge_recognition(canonical, label, hyp_jamo, min_agreement, drop_concealed, merge=None):
    """독립 인식기(CTC 자모) 출력으로 합성 충실도를 판정한다. 모두 L1(위치 없는 자모) 기준.

    agreement = 1 − 편집거리(L1(label), L1(hyp)) / |L1(label)|
    verdicts  = 교란 자리별 보존/은폐/오인식 (v2_metrics.classify_sites, C=기대 발음, R=라벨, H=인식기)
    버림: agreement < min_agreement, 또는 drop_concealed 이고 은폐 자리가 하나라도 있음
          (인식기가 그 자리를 기대 발음으로 들음 → TTS 가 오류를 되돌린 것으로 본다).
    L1 에서 기대 발음과 라벨이 같으면(끊어 읽기 등) 자리 검증은 못 한다(l1_visible=False).
    """
    merge = M.DEFAULT_MERGE_TABLE if merge is None else merge
    R = M.l1_tokens(label, merge)
    C = M.l1_tokens(canonical, merge)
    H = M.l1_from_jamo(hyp_jamo, merge)
    agreement = 1.0 - M.edit_distance(R, H) / len(R) if R else 0.0
    agree_c = 1.0 - M.edit_distance(C, H) / len(C) if C else 0.0
    sites = M.classify_sites(C, R, H) if C != R else []
    verdicts = [s["verdict"] for s in sites]
    reasons = []
    if agreement < min_agreement:
        reasons.append("low_agreement")
    if drop_concealed and M.CONCEALED in verdicts:
        reasons.append("concealed")
    return {"agreement": round(agreement, 4), "agreement_canonical": round(agree_c, 4),
            "verdicts": verdicts, "l1_visible": C != R, "hyp_l1": "".join(H),
            "keep": not reasons, "reasons": reasons}


def item_types(item):
    ts = sorted({p["type"] for p in item.get("perturbations") or []})
    return ts or ["none"]


def drop_table(items):
    """합성 후 결과 집계. items 원소: {"split", "perturbations", "status": kept|dropped|synth_fail,
    "reasons": [...], "agreement": float|None, "verdicts": [...], "l1_visible": bool}

    키 (분할, 유형). 유형 '__all__' 은 발화 단위 합계. 여러 유형이 든 발화는 유형마다 한 번씩 센다.
    반환: (counts{(split,type): Counter}, agreements{(split,type): [float]}, verdicts{(split,type): Counter})
    verdicts 는 교란 1개짜리 발화만 센다(자리와 유형을 1:1 로 잇기 위해).
    """
    counts, agrees, verds = defaultdict(Counter), defaultdict(list), defaultdict(Counter)
    for it in items:
        types = item_types(it)
        for t in types + ["__all__"]:
            c = counts[(it["split"], t)]
            c["n"] += 1
            if it["status"] == "synth_fail":
                c["synth_fail"] += 1
                continue
            c["synth"] += 1
            for r in it.get("reasons") or []:
                c[r] += 1
            c["dropped" if it["status"] == "dropped" else "kept"] += 1
            if it.get("perturbations") and not it.get("l1_visible", True):
                c["l1_invisible"] += 1            # 교란이 있는데 L1 에서 기대 발음과 같아 검증 못 함
            if it.get("agreement") is not None:
                agrees[(it["split"], t)].append(it["agreement"])
        if it["status"] != "synth_fail" and len(it.get("perturbations") or []) == 1:
            v = verds[(it["split"], types[0])]
            if not it.get("l1_visible", True):
                v["l1_invisible"] += 1
            for x in it.get("verdicts") or []:
                v[x] += 1
    return counts, agrees, verds


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

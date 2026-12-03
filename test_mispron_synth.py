"""
합성 오발음 생성기 단위 테스트 (mispron_synth.py)
================================================
교란 기록과 글자열의 일치, G2P 고정점 필터, 발화당 오류 개수 규칙, 무의미 음절열의 실제 단어 회피,
혼동 통계 분포, 분리 규칙(엔진·문장·단어·교란 어절) 위반 시 실패를 확인한다.
torch·numpy 없이 돈다(편집 PC 에서도 실행 가능). G2P 는 g2pk 설치 여부와 무관하게
폴백 G2P(korean_g2p_nomecab.G2pFallback, 어절 단위)로 고정한다.

실행:  python test_mispron_synth.py      (또는 python -m pytest test_mispron_synth.py)
"""

import copy
import json
import random
import unittest
from collections import Counter

import mispron_synth as S
import v2_metrics as M
from korean_g2p_nomecab import G2pFallback, _EojeolWiseG2p

G2P = _EojeolWiseG2p(G2pFallback())
CFG, _WARNS = S.load_config()

SENTENCES = [
    "데시벨 수치를 다시 확인해 주세요.",
    "외출할 때 티브이 꺼 줘.",
    "밥 먹었어요?",
    "혹시 헥타르 들어 보셨어요?",
    "어제 콤부차 먹어 봤는데 맛있었어요.",
    "오늘은 감바스랑 파에야를 다뤄 보겠습니다.",
]


def ctx_with(cfg=None, stats=None, lexicon=()):
    return S.PerturbContext(cfg or CFG, G2P, stats=stats, lexicon_bigrams=S.lexicon_bigrams(lexicon))


def cfg_with(**changes):
    """설정 사본에 점 경로로 값을 바꾼다: cfg_with(**{"drop_add.subtype_weights": {...}})."""
    cfg = copy.deepcopy(CFG)
    for path, val in changes.items():
        d = cfg
        keys = path.split(".")
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = val
    return cfg


def plans(ctx, type_weights, n_errors=1, seeds=60, sentences=SENTENCES):
    out = []
    for s in sentences:
        for seed in range(seeds):
            p = S.plan_sentence(s, ["w"], n_errors, ctx, random.Random(seed), S.new_tally(),
                                type_weights=type_weights)
            if p:
                out.append(p)
    return out


# ────────────────────────────────────────────
# 1. 교란 기록 ↔ 글자열
# ────────────────────────────────────────────
class TestRecords(unittest.TestCase):
    def test_plan_examples(self):
        # 계획서 §3.2 표의 예를 기록으로 표현하면 그대로 재현된다
        rec = {"type": "consonant_sub", "subtype": "manner", "slot": "onset", "eojeol": 0,
               "char": 1, "syl": 1, "from": "ㅊ", "to": "ㅌ", "c_syl": "치", "r_syl": "티"}
        self.assertEqual(S.apply_records("가치", [rec]), "가티")
        self.assertEqual(S.verify_records("가치", "가티", [rec]), [])
        rec = {"type": "drop_add", "subtype": "coda_drop", "slot": "coda", "eojeol": 0,
               "char": 0, "syl": 0, "from": "ㅂ", "to": "", "c_syl": "밥", "r_syl": "바"}
        self.assertEqual(S.apply_records("밥", [rec]), "바")
        recs = [{"type": "vowel_sub", "subtype": "vowel", "slot": "vowel", "eojeol": 0, "char": 0,
                 "syl": 0, "from": "ㅚ", "to": "ㅐ", "c_syl": "외", "r_syl": "애"},
                {"type": "vowel_sub", "subtype": "vowel", "slot": "vowel", "eojeol": 0, "char": 1,
                 "syl": 1, "from": "ㅜ", "to": "ㅡ", "c_syl": "출", "r_syl": "츨"}]
        self.assertEqual(S.apply_records("외출", recs), "애츨")

    def test_generated_records_match_strings(self):
        """모든 유형·개수에서: 기록을 기대 발음에 적용하면 라벨이 되고, 바뀐 자리는 기록 자리뿐이다."""
        ctx = ctx_with()
        n_checked = Counter()
        for typ in S.TYPES:
            for n in (1, 2, 3):
                for p in plans(ctx, {typ: 1.0}, n_errors=n, seeds=25):
                    self.assertEqual(S.verify_records(p["canonical"], p["label"], p["perturbations"]), [])
                    self.assertEqual(S.apply_records(p["canonical"], p["perturbations"]), p["label"])
                    self.assertEqual(p["n_errors"], n)
                    self.assertNotEqual(p["canonical"], p["label"])
                    for r in p["perturbations"]:
                        self.assertEqual(r["type"], typ)
                        if typ in S.JAMO_TYPES:
                            self.assertEqual(S.slot_value(r["c_syl"], r["slot"]), r["from"])
                            self.assertEqual(S.slot_value(r["r_syl"], r["slot"]), r["to"])
                            self.assertNotEqual(r["from"], r["to"])
                        n_checked[typ] += 1
        for typ in S.TYPES:
            self.assertGreater(n_checked[typ], 20, typ)

    def test_mixed_types_and_gap(self):
        ctx = ctx_with()
        for p in plans(ctx, None, n_errors=3, seeds=40):
            self.assertEqual(S.verify_records(p["canonical"], p["label"], p["perturbations"]), [])
            gs = sorted(r["syl"] for r in p["perturbations"] if "syl" in r)
            # 기본 min_gap_syllables=1 → 자모 교란끼리 바로 붙지 않는다
            self.assertTrue(all(b - a >= 2 for a, b in zip(gs, gs[1:])), gs)

    def test_verify_detects_mismatch(self):
        rec = {"type": "consonant_sub", "subtype": "manner", "slot": "onset", "eojeol": 0,
               "char": 1, "syl": 1, "from": "ㅊ", "to": "ㅌ", "c_syl": "치", "r_syl": "티"}
        self.assertTrue(S.verify_records("가치", "카티", [rec]))          # 기록에 없는 자리가 바뀜
        self.assertTrue(S.verify_records("가치", "가치", [rec]))          # 기록 자리가 안 바뀜
        bad = dict(rec, to="ㅍ")
        self.assertTrue(S.verify_records("가치", "가티", [bad]))          # 기록의 to 가 글자와 다름
        self.assertTrue(S.verify_records("가치", "가티", [dict(rec, syl=0)]))
        with self.assertRaises(ValueError):
            S.apply_records("가치", [dict(rec, c_syl="지")])

    def test_eval_sites_compatible(self):
        """v2 평가 도구(L2)로 보면 교란 1개짜리는 자리가 생기고, H=R 이면 모두 보존, H=C 면 모두 은폐."""
        ctx = ctx_with()
        n = 0
        for typ in ("consonant_sub", "vowel_sub", "drop_add", "nonsense", "segmented"):
            for p in plans(ctx, {typ: 1.0}, n_errors=1, seeds=10):
                C, R = M.l2_tokens(p["canonical"]), M.l2_tokens(p["label"])
                sites = M.classify_sites(C, R, R)
                self.assertGreaterEqual(len(sites), 1, p)
                self.assertTrue(all(s["verdict"] == M.PRESERVED for s in sites))
                self.assertTrue(all(s["verdict"] == M.CONCEALED for s in M.classify_sites(C, R, C)))
                n += 1
        self.assertGreater(n, 40)


# ────────────────────────────────────────────
# 2. G2P 고정점 필터
# ────────────────────────────────────────────
class TestG2PFilter(unittest.TestCase):
    def test_labels_are_g2p_fixed_points(self):
        ctx = ctx_with()
        for typ in S.TYPES:
            for p in plans(ctx, {typ: 1.0}, n_errors=2, seeds=20):
                if typ == "segmented":
                    # 끊어 읽기 라벨은 일부러 고정점이 아니다(먹을까). 합성 단위가 각각 고정점이어야 한다
                    self.assertTrue(all(ctx.fixed(u["text"]) for u in p["tts_units"]))
                else:
                    self.assertTrue(ctx.fixed(p["label"]), p["label"])
                    self.assertEqual(G2P(p["label"]), p["label"])

    def test_liaison_coda_add_rejected(self):
        # 받침 뒤 모음 → G2P 가 연음한다(각아 → 가가). 이런 글자열은 TTS 가 연음해 읽으므로 쓰지 않는다
        ctx = ctx_with(cfg_with(**{"drop_add.subtype_weights": {"onset_drop": 0, "coda_drop": 0,
                                                                  "onset_add": 0, "coda_add": 1},
                                   "drop_add.coda_add_inventory": ["ㄱ"]}))
        self.assertFalse(ctx.fixed("각아"))
        tally = S.new_tally()
        labels = Counter()
        for seed in range(80):
            p = S.plan_sentence("가아", [], 1, ctx, random.Random(seed), tally,
                                type_weights={"drop_add": 1.0})
            self.assertIsNotNone(p)
            labels[p["label"]] += 1
        self.assertEqual(set(labels), {"가악"})
        self.assertGreater(tally["drop_add"]["g2p_reject"], 0)

    def test_canonical_not_fixed_is_skipped(self):
        rot = str.maketrans("가나다", "나다가")              # 멱등이 아닌 가짜 G2P
        fake = S.PerturbContext(CFG, lambda t, descriptive=True: t.translate(rot))
        tally = S.new_tally()
        self.assertIsNone(S.plan_sentence("가", [], 1, fake, random.Random(0), tally))
        self.assertEqual(tally["_sent"]["canonical_not_fixed"], 1)


# ────────────────────────────────────────────
# 3. 발화당 오류 개수
# ────────────────────────────────────────────
class TestErrorCounts(unittest.TestCase):
    def test_test_split_is_always_one(self):
        rng = random.Random(0)
        self.assertEqual({S.choose_n_errors(rng, CFG["n_errors"]["test"]) for _ in range(500)}, {1})

    def test_train_distribution_has_zero(self):
        dist = CFG["n_errors"]["train"]
        rng = random.Random(1)
        cnt = Counter(S.choose_n_errors(rng, dist) for _ in range(8000))
        tot = sum(dist.values())
        self.assertGreater(cnt[0], 0)
        self.assertLessEqual(max(cnt), 3)
        for k, w in dist.items():
            self.assertAlmostEqual(cnt[k] / 8000, w / tot, delta=0.03)

    def test_zero_error_item(self):
        p = S.plan_sentence("밥 먹었어요?", [], 0, ctx_with(), random.Random(0), S.new_tally())
        self.assertEqual(p["label"], p["canonical"])
        self.assertEqual(p["perturbations"], [])

    def test_config_rules(self):
        with open(S.DEFAULT_CONFIG, encoding="utf-8") as f:
            raw = json.load(f)
        bad = copy.deepcopy(raw)
        bad["n_errors"]["test"] = {"1": 0.5, "2": 0.5}
        with self.assertRaises(S.ConfigError):
            S.validate_config(bad)
        bad = copy.deepcopy(raw)
        bad["n_errors"]["train"] = {"1": 1.0, "2": 1.0}
        with self.assertRaises(S.ConfigError):
            S.validate_config(bad)
        bad = copy.deepcopy(raw)
        bad["type_weights"]["consonant_sub"] = -1
        with self.assertRaises(S.ConfigError):
            S.validate_config(bad)
        bad = copy.deepcopy(raw)
        bad["consonant_sub"]["onset"]["phonation"].append(["ㄱ", "x"])
        with self.assertRaises(S.ConfigError):
            S.validate_config(bad)
        for voices in ([], "ko-KR-Wavenet-A", [""], ["ko-KR-Standard-A", "ko-KR-Neural2-A"]):
            bad = copy.deepcopy(raw)
            bad["engines"]["gcloud"]["voices"] = voices
            with self.assertRaises(S.ConfigError):
                S.validate_config(bad)
        for sp in ({"method": "pitch_tempo", "speed_range": [0.9, 1.1]},     # 위상 보코더 방식은 뺐다
                   {"method": "speed", "speed_range": [1.1, 0.9]},
                   {"method": "speed", "speed_range": [0.3, 1.0]}):
            bad = copy.deepcopy(raw)
            bad["speaker_perturb"] = sp
            with self.assertRaises(S.ConfigError):
                S.validate_config(bad)

    def test_gcloud_free_tiers_only(self):
        import tts_gcloud as G
        self.assertEqual(G.voice_tier("ko-KR-Wavenet-A"), "Wavenet")
        self.assertEqual(G.voice_tier("ko-KR-Standard-D"), "Standard")
        G.check_tiers(CFG["engines"]["gcloud"]["voices"])            # 기본 설정은 무료 등급만
        for bad in (["ko-KR-Neural2-A"], ["ko-KR-Studio-A"], ["ko-KR-Chirp3-HD-Aoede"], []):
            with self.assertRaises(SystemExit):
                G.check_tiers(bad)

    def test_speed_factor(self):
        lo, hi = CFG["speaker_perturb"]["speed_range"]
        fs = [S.sample_speed(S.item_rng(42, "synth", i), CFG) for i in range(500)]
        self.assertTrue(all(lo <= f <= hi for f in fs))
        self.assertLess(min(fs), 0.92)
        self.assertGreater(max(fs), 1.08)
        self.assertEqual(fs[:5], [S.sample_speed(S.item_rng(42, "synth", i), CFG) for i in range(5)])

    def test_segmented_off_by_default(self):
        self.assertEqual(CFG["type_weights"]["segmented"], 0.0)
        ctx = ctx_with()
        for p in plans(ctx, None, n_errors=3, seeds=30):
            self.assertNotIn("segmented", {r["type"] for r in p["perturbations"]})


# ────────────────────────────────────────────
# 4. 무의미 음절열
# ────────────────────────────────────────────
class TestNonsense(unittest.TestCase):
    def test_no_lexicon_bigram(self):
        # 음절 후보가 가·강·바·방 뿐이고 '가방'이 실제 단어 → 무의미 음절열에 '가방'이 끼면 안 된다
        cfg = cfg_with(**{"nonsense.onsets": ["ㄱ", "ㅂ"], "nonsense.vowels": ["ㅏ"],
                          "nonsense.codas": ["ㅇ"], "nonsense.coda_prob": 0.5})
        ctx = ctx_with(cfg, lexicon=["가방을 샀어요"])
        seen = Counter()
        tally = S.new_tally()
        for seed in range(300):
            s = S.make_nonsense(random.Random(seed), 3, ctx, tally=tally)
            if s:
                seen[s] += 1
                self.assertNotIn("가방", s)
        self.assertGreater(len(seen), 3)
        self.assertGreater(tally["nonsense"]["lexicon_reject"], 0)

    def test_nonsense_in_sentence(self):
        lex = ["데시벨 수치를 다시 확인해 주세요"]
        ctx = ctx_with(lexicon=lex)
        bg = S.lexicon_bigrams(lex + [G2P(x) for x in lex])
        for p in plans(ctx, {"nonsense": 1.0}, n_errors=1, seeds=30):
            (r,) = p["perturbations"]
            self.assertEqual(len(r["to"]), len(r["from"]))
            self.assertFalse(S.has_lexicon_bigram(r["to"], bg))
            self.assertTrue(ctx.fixed(p["label"]))


# ────────────────────────────────────────────
# 5. 혼동 통계
# ────────────────────────────────────────────
class TestConfusionStats(unittest.TestCase):
    STATS = {"format": "mispron_confusion_v1", "source": "test",
             "onset": {"ㅊ": {"ㅊ": 900, "ㅌ": 90, "ㅎ": 10}},
             "vowel": {},
             "coda": {"ㅂ": {"ㅂ": 50, "": 50}}}

    def test_sampling_follows_stats(self):
        stats = S.load_confusion(self.STATS)
        ctx = ctx_with(stats=stats)
        cnt = Counter()
        for seed in range(1000):
            p = S.plan_sentence("가치", [], 1, ctx, random.Random(seed), S.new_tally(),
                                type_weights={"consonant_sub": 1.0})
            cnt[p["label"]] += 1
        self.assertEqual(set(cnt), {"가티", "가히"})             # ㅊ→ㅎ 는 규칙표엔 없고 통계에만 있다
        self.assertAlmostEqual(cnt["가티"] / 1000, 0.9, delta=0.04)

    def test_drop_from_stats_and_type_weights(self):
        stats = S.load_confusion(self.STATS)
        ctx = ctx_with(stats=stats)
        p = S.plan_sentence("밥", [], 1, ctx, random.Random(0), S.new_tally(),
                            type_weights={"drop_add": 1.0})
        self.assertEqual(p["label"], "바")
        w = S.effective_type_weights(CFG, stats)
        self.assertAlmostEqual(w["consonant_sub"] + w["vowel_sub"] + w["drop_add"], 3.0)
        self.assertAlmostEqual(w["consonant_sub"] / w["drop_add"], 100 / 50)
        self.assertEqual(w["vowel_sub"], 0.0)
        self.assertEqual(w["nonsense"], CFG["type_weights"]["nonsense"])

    def test_bad_stats(self):
        with self.assertRaises(S.ConfigError):
            S.load_confusion({"format": "x"})
        with self.assertRaises(S.ConfigError):
            S.load_confusion({"format": "mispron_confusion_v1", "onset": {"a": {"ㄱ": 1}}})
        with self.assertRaises(S.ConfigError):
            S.load_confusion({"format": "mispron_confusion_v1", "coda": {"ㅂ": {"ㅃ": 1}}})


# ────────────────────────────────────────────
# 6. 분리 규칙
# ────────────────────────────────────────────
def _row(rid, split, transcript, label, words, engine, perts, canonical=None):
    return {"id": rid, "split": split, "transcript": transcript, "canonical": canonical or transcript,
            "label": label, "words": words, "tts_engine": engine, "perturbations": perts,
            "n_errors": len(perts)}


def _rec(w, c, g, frm, to, cs, rs, slot="onset"):
    return {"type": "consonant_sub", "subtype": "place", "slot": slot, "eojeol": w, "char": c,
            "syl": g, "from": frm, "to": to, "c_syl": cs, "r_syl": rs}


class TestSplitRules(unittest.TestCase):
    def setUp(self):
        self.train = [_row("b2_0", "train", "데시벨 수치를 확인해", "데시벨 수치를 확인해",
                           ["데시벨"], "melo", [])]
        self.test = [_row("t2_0", "test", "헥타르 단위로 환산", "헥타르 단위로 환산",
                          ["헥타르"], "gtts", [_rec(0, 0, 0, "ㅎ", "ㄱ", "헥", "겍")])]
        self.test[0]["label"] = "겍타르 단위로 환산"

    def test_valid_split_passes(self):
        info = S.check_split(self.train, self.test)
        self.assertEqual(info["test_sites"], 1)

    def test_shared_sentence_fails(self):
        self.train.append(_row("b2_1", "train", "헥타르 단위로 환산", "헥타르 단위로 환산", [], "melo", []))
        with self.assertRaises(S.SplitRuleError):
            S.check_split(self.train, self.test)

    def test_shared_word_fails(self):
        self.train.append(_row("b2_1", "train", "어제 헥타르", "어제 헥타르", ["헥타르"], "melo", []))
        with self.assertRaises(S.SplitRuleError):
            S.check_split(self.train, self.test)

    def test_test_site_eojeol_in_train_fails(self):
        # 시험 교란 어절의 라벨 형('겍타르')이 학습 라벨에 있다
        self.train.append(_row("b2_1", "train", "어제 회의", "겍타르 회의", ["회의"], "melo", []))
        with self.assertRaisesRegex(S.SplitRuleError, "교란 어절"):
            S.check_split(self.train, self.test)

    def test_test_site_contains_train_word_fails(self):
        self.test[0]["words"] = ["킬로데시벨"]
        self.test[0]["transcript"] = self.test[0]["canonical"] = "킬로데시벨 단위로 환산"
        self.test[0]["perturbations"] = [_rec(0, 0, 0, "ㅋ", "ㄱ", "킬", "길")]
        self.test[0]["label"] = "길로데시벨 단위로 환산"
        with self.assertRaisesRegex(S.SplitRuleError, "학습 단어"):
            S.check_split(self.train, self.test)

    def test_test_row_must_have_one_error(self):
        self.test[0]["perturbations"].append(_rec(1, 0, 3, "ㄷ", "ㅌ", "단", "탄"))
        self.test[0]["n_errors"] = 2
        with self.assertRaises(S.SplitRuleError):
            S.check_split(self.train, self.test)

    def test_engine_overlap_fails(self):
        self.test[0]["tts_engine"] = "melo"
        with self.assertRaisesRegex(S.SplitRuleError, "겹친다"):
            S.check_split(self.train, self.test)

    def test_banned_train_engines(self):
        for e in ("gtts", "mms", "xtts"):
            with self.assertRaisesRegex(S.EngineRuleError, e):
                S.validate_engines([e], ["melo"])
            self.train[0]["tts_engine"] = e
            self.test[0]["tts_engine"] = "melo"
            with self.assertRaises(S.SplitRuleError):
                S.check_split(self.train, self.test)
        with self.assertRaises(S.EngineRuleError):
            S.validate_engines(["some_new_tts"], ["gtts"])      # 등록 안 된 학습 엔진
        with self.assertRaises(S.EngineRuleError):
            S.validate_engines(["melo"], ["melo"])              # 겹침
        with self.assertRaises(S.EngineRuleError):
            S.validate_engines([], ["gtts"])                    # 학습 엔진 없음
        S.validate_engines(["melo"], ["gtts"])                  # 이번 배선 확인 조합은 통과
        S.validate_engines(["melo"], ["gcloud"])                # 평가 엔진 Google Cloud TTS
        with self.assertRaises(S.EngineRuleError):
            S.validate_engines(["melo", "gcloud"], ["gcloud"])
        S.validate_engines([], ["gtts"], need_train=False)      # T2 만 만들 때

    def test_carrier_split_disjoint(self):
        import loanword_corpus as LC
        tr, te = S.split_carriers(LC.CARRIERS_COMMON, LC.CARRIERS_BY_CAT, LC.CARRIERS_PAIR, 0.5, 42)

        def all_t(p):
            return set(p["common"]) | {t for ts in p["by_cat"].values() for t in ts} | set(p["pair"])
        self.assertFalse(all_t(tr) & all_t(te))
        for p in (tr, te):
            self.assertTrue(p["common"] and p["pair"])
        self.assertEqual((tr, te), S.split_carriers(LC.CARRIERS_COMMON, LC.CARRIERS_BY_CAT,
                                                    LC.CARRIERS_PAIR, 0.5, 42))

    def test_text_plan_obeys_rules(self):
        """텍스트 단계 전체(문장 풀 → 교란)가 분리 규칙을 지킨다. 시험은 전부 오류 1개."""
        plan = S.build_text_plan(ctx_with(), n_train=150, n_test=150, train_variants=2)
        tr = [i for i in plan["items"] if i["split"] == "train"]
        te = [i for i in plan["items"] if i["split"] == "test"]
        self.assertGreater(len(tr), 200)
        self.assertGreater(len(te), 120)
        self.assertTrue(all(i["n_errors"] == 1 for i in te))
        self.assertIn(0, {i["n_errors"] for i in tr})
        S.check_split(tr, te, check_engines=False)
        # 같은 설정이면 같은 계획 (시드 고정)
        again = S.build_text_plan(ctx_with(), n_train=150, n_test=150, train_variants=2)
        self.assertEqual([i["label"] for i in plan["items"]], [i["label"] for i in again["items"]])

    def test_b2_only_against_existing_t2(self):
        """T2 를 먼저 만들고 B2 만 다시 만들 때도 T2 기준으로 분리된다."""
        ctx = ctx_with()
        t2 = [i for i in S.build_text_plan(ctx, make=("test",), n_test=100)["items"]]
        b2 = S.build_text_plan(ctx, make=("train",), n_train=200, seed=7, t2_rows=t2)["items"]
        self.assertTrue(b2 and all(i["split"] == "train" for i in b2))
        S.check_split(b2, t2, check_engines=False)


# ────────────────────────────────────────────
# 7. 인식기 판정·집계
# ────────────────────────────────────────────
def jamo(text):
    """음절열 → CTC 모델이 낼 법한 위치 없는 자모 열 (초성 ㅇ 제외)."""
    return M.l1_tokens(text, {})


class TestRecognitionJudge(unittest.TestCase):
    def test_keep_preserved(self):
        j = S.judge_recognition("가치 해볼까", "가티 해볼까", jamo("가티 해볼까"), 0.7, True)
        self.assertTrue(j["keep"])
        self.assertEqual(j["verdicts"], [M.PRESERVED])
        self.assertEqual(j["agreement"], 1.0)

    def test_drop_concealed(self):
        # TTS 가 '가티'를 '가치'로 읽었다고 인식기가 들음 → 버린다(끄면 남긴다)
        j = S.judge_recognition("가치 해볼까", "가티 해볼까", jamo("가치 해볼까"), 0.7, True)
        self.assertFalse(j["keep"])
        self.assertEqual(j["reasons"], ["concealed"])
        self.assertTrue(S.judge_recognition("가치 해볼까", "가티 해볼까", jamo("가치 해볼까"),
                                            0.7, False)["keep"])

    def test_drop_low_agreement(self):
        j = S.judge_recognition("가치 해볼까", "가티 해볼까", jamo("나무"), 0.7, True)
        self.assertIn("low_agreement", j["reasons"])
        self.assertFalse(j["keep"])

    def test_l1_invisible(self):
        # 끊어 읽기(머거 → 먹어)는 위치 없는 자모에서 같아 자리 검증이 안 된다
        j = S.judge_recognition("머거", "먹어", jamo("머거"), 0.7, True)
        self.assertFalse(j["l1_visible"])
        self.assertTrue(j["keep"])

    def test_drop_table(self):
        items = [
            {"split": "test", "perturbations": [{"type": "vowel_sub"}], "status": "kept",
             "reasons": [], "agreement": 0.9, "verdicts": ["preserved"], "l1_visible": True},
            {"split": "test", "perturbations": [{"type": "vowel_sub"}], "status": "dropped",
             "reasons": ["low_agreement", "concealed"], "agreement": 0.5,
             "verdicts": ["concealed"], "l1_visible": True},
            {"split": "test", "perturbations": [{"type": "vowel_sub"}], "status": "synth_fail"},
            {"split": "train", "perturbations": [{"type": "vowel_sub"}, {"type": "nonsense"}],
             "status": "dropped", "reasons": ["low_agreement"], "agreement": 0.4,
             "verdicts": [], "l1_visible": True},
            {"split": "train", "perturbations": [], "status": "kept", "reasons": [],
             "agreement": 1.0, "verdicts": [], "l1_visible": False},
        ]
        counts, agrees, verds = S.drop_table(items)
        c = counts[("test", "vowel_sub")]
        self.assertEqual((c["n"], c["synth_fail"], c["synth"], c["kept"], c["dropped"]), (3, 1, 2, 1, 1))
        self.assertEqual((c["low_agreement"], c["concealed"]), (1, 1))
        self.assertEqual(counts[("train", "vowel_sub")]["dropped"], 1)
        self.assertEqual(counts[("train", "nonsense")]["dropped"], 1)
        self.assertEqual(counts[("train", "__all__")]["n"], 2)
        self.assertEqual(counts[("train", "none")]["kept"], 1)
        self.assertEqual(counts[("train", "none")]["l1_invisible"], 0)   # 오류 없음은 안 센다
        self.assertEqual(verds[("test", "vowel_sub")], Counter({"preserved": 1, "concealed": 1}))
        self.assertEqual(sorted(agrees[("test", "vowel_sub")]), [0.5, 0.9])
        self.assertAlmostEqual(S.quantile([1, 2, 3, 4], 0.5), 2.5)


if __name__ == "__main__":
    unittest.main(verbosity=1)

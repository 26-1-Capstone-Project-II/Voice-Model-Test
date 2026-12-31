"""
v2 평가 지표 단위 테스트 (v2_metrics.py)
========================================
손으로 만든 예제로 두 층 자모 열, 편집 거리, 보존·은폐·오인식 판정, CTC 출력 매핑을 확인한다.
torch·numpy 없이 돈다(편집 PC 에서도 실행 가능).

실행:  python test_v2_metrics.py      (또는 python -m pytest test_v2_metrics.py)
"""

import unittest

import v2_metrics as M

P, C_, X = M.PRESERVED, M.CONCEALED, M.MISRECOGNIZED


def verdicts(canonical, asheard, hyp, layer="l2", merge=None):
    """음절 문자열 세 개 → 자리별 판정 리스트."""
    if layer == "l2":
        tok = M.l2_tokens
    else:
        tok = lambda s: M.l1_tokens(s, merge)  # noqa: E731
    return [s["verdict"] for s in M.classify_sites(tok(canonical), tok(asheard), tok(hyp))]


class TestTokenLayers(unittest.TestCase):
    def test_l2_tokens(self):
        self.assertEqual(M.l2_tokens("먹어"), ["ㅁ", "ㅓ", "_ㄱ", "ㅇ", "ㅓ"])
        self.assertEqual(M.l2_tokens("머거"), ["ㅁ", "ㅓ", "ㄱ", "ㅓ"])
        self.assertEqual(M.l2_tokens("닭"), ["ㄷ", "ㅏ", "_ㄺ"])        # 겹받침은 한 토큰

    def test_l1_makes_liaison_equal(self):
        # 위치 없는 층에서는 '먹어'와 '머거'가 같아진다 (요약에 적는 성질)
        self.assertEqual(M.l1_tokens("먹어"), M.l1_tokens("머거"))
        self.assertEqual(M.l1_tokens("먹어"), ["ㅁ", "ㅓ", "ㄱ", "ㅓ"])
        self.assertNotEqual(M.l2_tokens("먹어"), M.l2_tokens("머거"))

    def test_l1_drops_onset_ieung_keeps_coda_ieung(self):
        self.assertEqual(M.l1_tokens("아", {}), ["ㅏ"])
        self.assertEqual(M.l1_tokens("앙", {}), ["ㅏ", "ㅇ"])

    def test_l1_splits_compound_coda(self):
        self.assertEqual(M.l1_tokens("닭", {}), ["ㄷ", "ㅏ", "ㄹ", "ㄱ"])
        self.assertEqual(M.l1_tokens("값", {}), ["ㄱ", "ㅏ", "ㅂ", "ㅅ"])
        self.assertEqual(M.l1_tokens("있", {}), ["ㅣ", "ㅆ"])           # 쌍받침은 그대로

    def test_l1_merge(self):
        self.assertEqual(M.l1_tokens("개"), M.l1_tokens("게"))          # 기본 병합 ㅐ→ㅔ
        self.assertEqual(M.l1_tokens("외"), ["ㅞ"])
        self.assertEqual(M.l1_tokens("왜"), ["ㅞ"])
        self.assertEqual(M.l1_tokens("외", {}), ["ㅚ"])                 # 병합 끔
        self.assertNotEqual(M.l1_tokens("개", {}), M.l1_tokens("게", {}))

    def test_parse_merge(self):
        self.assertEqual(M.parse_merge("ㅔ=ㅐ,ㅞ=ㅙ=ㅚ"), {"ㅐ": "ㅔ", "ㅙ": "ㅞ", "ㅚ": "ㅞ"})
        self.assertEqual(M.parse_merge(""), {})
        with self.assertRaises(ValueError):
            M.parse_merge("a=b")

    def test_normalization(self):
        self.assertEqual(M.hangul_syllables("가, 나 3!"), ["가", "나"])
        self.assertEqual(M.count_nonhangul("가, 나 3!"), 3)
        # 조합형 자모 시퀀스는 NFC 로 음절이 된다
        self.assertEqual(M.hangul_syllables("가"), ["가"])


class TestEditDistance(unittest.TestCase):
    def test_values(self):
        self.assertEqual(M.edit_distance(list("가치"), list("가티")), 1)
        self.assertEqual(M.edit_distance(list("가치"), list("")), 2)
        self.assertEqual(M.edit_distance(list(""), list("가")), 1)
        self.assertEqual(M.edit_distance(list("kitten"), list("sitting")), 3)
        self.assertEqual(M.edit_distance(M.l2_tokens("먹어"), M.l2_tokens("머거")), 2)

    def test_align_matches_distance(self):
        for a, b in [("kitten", "sitting"), ("가나다라", "가다라마"), ("", "abc"), ("abc", "")]:
            ops = M.align(list(a), list(b))
            cost = sum(op != "eq" for op, _, _ in ops)
            self.assertEqual(cost, M.edit_distance(list(a), list(b)), (a, b))
            # 정렬을 따라가면 양쪽 열이 그대로 복원된다
            self.assertEqual("".join(a[i] for op, i, _ in ops if op != "ins"), a)
            self.assertEqual("".join(b[j] for op, _, j in ops if op != "del"), b)


class TestPreservation(unittest.TestCase):
    """기대 '가치', 들린 대로 '가티' (ㅊ→ㅌ 대치 한 자리)."""

    def check(self, hyp, expected):
        for layer in ("l2", "l1"):
            self.assertEqual(verdicts("가치", "가티", hyp, layer), [expected], (hyp, layer))

    def test_concealed(self):
        self.check("가치", C_)

    def test_preserved(self):
        self.check("가티", P)

    def test_misrecognized(self):
        self.check("가피", X)

    def test_syllable_dropped(self):
        self.check("가", X)              # 그 음절이 출력에서 빠짐
        self.check("", X)                # 출력 전체가 빔

    def test_prefix_insertion(self):
        self.check("아가티", P)           # 앞에 글자가 끼어듦 — 그 자리 판정은 그대로
        self.check("아가치", C_)
        self.check("나가티", P)

    def test_insertion_right_before_site(self):
        self.check("가으티", P)           # 자리 바로 앞에 낀 음절은 오류율에서 센다
        self.check("가으치", C_)

    def test_suffix_insertion(self):
        self.check("가티아", P)
        self.check("가치아", C_)

    def test_no_sites_when_canonical_equals_asheard(self):
        self.assertEqual(verdicts("가치", "가치", "가티"), [])


class TestDeletionAndInsertionSites(unittest.TestCase):
    def test_coda_deleted_in_speech(self):
        # 기대 '밥', 들린 대로 '바' (종성 탈락)
        for layer in ("l2", "l1"):
            self.assertEqual(verdicts("밥", "바", "밥", layer), [C_], layer)
            self.assertEqual(verdicts("밥", "바", "바", layer), [P], layer)
            self.assertEqual(verdicts("밥", "바", "밤", layer), [X], layer)
            # 출력이 비면 "종성이 없다"를 보존으로 세지 않는다 (양옆 기준 토큰이 없음)
            self.assertEqual(verdicts("밥", "바", "", layer), [X], layer)

    def test_coda_added_in_speech(self):
        # 기대 '가', 들린 대로 '각' (종성 첨가)
        for layer in ("l2", "l1"):
            self.assertEqual(verdicts("가", "각", "각", layer), [P], layer)
            self.assertEqual(verdicts("가", "각", "가", layer), [C_], layer)
            self.assertEqual(verdicts("가", "각", "간", layer), [X], layer)
            self.assertEqual(verdicts("가", "각", "", layer), [X], layer)

    def test_syllable_deleted_in_speech(self):
        # 기대 '머글까', 들린 대로 '머까' (음절 탈락)
        self.assertEqual(verdicts("머글까", "머까", "머글까"), [C_])
        self.assertEqual(verdicts("머글까", "머까", "머까"), [P])
        self.assertEqual(verdicts("머글까", "머까", "머그까"), [X])

    def test_repeated_tokens_same_tie_break(self):
        # L1 에서 '각가' vs '가가' 는 어느 ㄱ 이 빠졌는지 동률이다.
        # R 을 축으로 같은 규칙으로 정렬하므로 H=C 면 은폐, H=R 이면 보존으로 나와야 한다.
        self.assertEqual(verdicts("각가", "가가", "각가", "l1"), [C_])
        self.assertEqual(verdicts("각가", "가가", "가가", "l1"), [P])
        self.assertEqual(verdicts("가가가", "가가", "가가가", "l1"), [C_])

    def test_adjacent_changes_form_one_site(self):
        # 기대 '가치', 들린 대로 '가투' — ㅊ→ㅌ, ㅣ→ㅜ 가 이어져 한 자리
        self.assertEqual(verdicts("가치", "가투", "가투"), [P])
        self.assertEqual(verdicts("가치", "가투", "가치"), [C_])
        self.assertEqual(verdicts("가치", "가투", "가티"), [X])

    def test_two_sites_mixed(self):
        # 기대 '외출', 들린 대로 '애츨' (계획서 C2 예시) — 자리 두 개
        for layer in ("l2", "l1"):
            self.assertEqual(verdicts("외출", "애츨", "외츨", layer), [C_, P], layer)
            self.assertEqual(verdicts("외출", "애츨", "애출", layer), [P, C_], layer)
            self.assertEqual(verdicts("외출", "애츨", "애츨", layer), [P, P], layer)

    def test_l1_hides_liaison_site(self):
        # 기대 '머거'(연음), 들린 대로 '먹어'(끊어 읽기): L2 에는 자리가 있고 L1 에는 없다
        self.assertTrue(verdicts("머거", "먹어", "머거", "l2"))
        self.assertEqual(verdicts("머거", "먹어", "머거", "l1"), [])

    def test_site_fields_and_counts(self):
        sites = M.classify_sites(M.l2_tokens("가치"), M.l2_tokens("가티"), M.l2_tokens("가피"))
        self.assertEqual(sites, [{"r_pos": 2, "C": "ㅊ", "R": "ㅌ", "H": "ㅍ", "verdict": X}])
        agg = M.site_counts([sites, [], sites])
        self.assertEqual((agg["n_sites"], agg["n_utts"], agg[X]), (2, 2, 2))
        self.assertEqual(agg["misrecognized_rate"], 1.0)
        self.assertIsNone(M.site_counts([[]])["preserved_rate"])


class TestCtcTokenMaps(unittest.TestCase):
    # slplab-mfa vocab.json (리비전 e26ff9d) 의 음소 기호 40개
    MFA_VOCAB = ["A", "B", "BB", "CHh", "D", "DD", "E", "EO", "EU", "G", "GG", "H", "I", "J",
                 "JJ", "Kh", "L", "M", "N", "NG", "O", "Ph", "R", "S", "SS", "Th", "U", "euI",
                 "iA", "iE", "iEO", "iO", "iU", "k", "oA", "oE", "p", "t", "uEO", "uI"]

    def test_mfa_vocab_fully_mapped(self):
        _, unmapped = M.mfa_to_compat(self.MFA_VOCAB + ["|", "[PAD]", "[UNK]"])
        self.assertEqual(unmapped, [])

    def test_mfa_sequences(self):
        def l1(seq):
            return M.l1_from_jamo(M.mfa_to_compat(seq)[0])
        self.assertEqual(l1(["G", "A", "CHh", "I"]), M.l1_tokens("가치"))
        self.assertEqual(l1(["B", "A", "p", "|"]), M.l1_tokens("밥"))
        self.assertEqual(l1(["oE", "CHh", "U", "L"]), M.l1_tokens("외출"))
        self.assertEqual(l1(["E"]), M.l1_tokens("애"))
        self.assertEqual(l1(["E"]), M.l1_tokens("에"))
        self.assertEqual(l1(["M", "EO", "G", "EO"]), M.l1_tokens("먹어"))

    def test_jamo_vocab_conjoining_all_mapped(self):
        conj = ([chr(c) for c in range(0x1100, 0x1113) if c != 0x110B]
                + [chr(c) for c in range(0x1161, 0x1176)]
                + [chr(c) for c in range(0x11A8, 0x11C3)])
        out, unmapped = M.ctc_jamo_to_compat(conj)
        self.assertEqual(unmapped, [])
        self.assertEqual(len(out), len(conj))
        self.assertEqual(M.ctc_jamo_to_compat(["ᄋ"]), ([], []))   # 초성 ㅇ 은 뺀다

    def test_jamo_sequences(self):
        def l1(seq):
            return M.l1_from_jamo(M.ctc_jamo_to_compat(seq)[0])
        self.assertEqual(l1(["ㅕ", "ㄱ", "ㅣ"]), M.l1_tokens("여기"))           # 모델 카드 예시 형식
        self.assertEqual(l1(["ᄀ", "ᅡ", "ᆨ"]), M.l1_tokens("각"))  # 첫가끝 섞임
        self.assertEqual(l1(["ㄷ", "ㅏ", "ㄺ"]), M.l1_tokens("닭"))
        self.assertEqual(l1(["|", "<pad>", "<unk>", "<s>", "</s>"]), [])
        self.assertEqual(M.ctc_jamo_to_compat(["ㄱ", "x"]), (["ㄱ"], ["x"]))


def _no_row(hyp, lp):
    """eval_v2.run_noise_only 의 음절 출력 행과 같은 모양 (n_out = 공백 뺀 원문 길이)."""
    return {"hyp": hyp, "n_out": len("".join(hyp.split())), "avg_logprob": lp}


class TestNoiseOnly(unittest.TestCase):
    # 서버 기준선(20261130) current 의 noise-only 50클립 출력 분포. avgLogProb 는 손으로 정한 값.
    ROWS = ([_no_row(".", -0.3)] * 30 + [_no_row("아", -0.5)] * 16 + [_no_row("응.", -1.0)] * 2
            + [_no_row("뭐", -0.9), _no_row("모르게써.", -0.7)])

    def test_server_distribution(self):
        s = M.noise_only_stats(self.ROWS, "syllable", -0.8)
        self.assertEqual(s["n"], 50)
        self.assertEqual(s["n_halluc"], 20)                       # 아 16 + 응. 2 + 뭐 + 모르게써.
        self.assertAlmostEqual(s["halluc_rate"], 0.40)
        self.assertAlmostEqual(s["halluc_rate_legacy"], 0.06)     # 서버 요약의 구 정의 값과 같다
        self.assertAlmostEqual(s["avg_logprob_when_halluc"], -11.6 / 20)
        self.assertAlmostEqual(s["margin"], -0.8 + 11.6 / 20)
        self.assertAlmostEqual(s["gate_pass_rate"], 17 / 20)      # 아 16 + 모르게써. (≥ -0.8)
        self.assertAlmostEqual(s["app_exposed_rate"], 17 / 50)
        self.assertEqual(s["top_outputs"][:2], [[".", 30], ["아", 16]])

    def test_punctuation_only_is_not_hallucination(self):
        s = M.noise_only_stats([_no_row(".", -0.1), _no_row("…", -0.1), _no_row("", None),
                                _no_row("♪", -0.1)], "syllable", -0.8)
        self.assertEqual(s["n_halluc"], 0)
        self.assertIsNone(s["avg_logprob_when_halluc"])
        self.assertEqual(s["app_exposed_rate"], 0)

    def test_any_letter_counts(self):
        # 앱 화면에 뜨는 글자면 한글이 아니어도 환각이다 (Whisper 원본의 영문·숫자 출력)
        for hyp in ("아", "Thank you.", "1", "ㅋ"):
            self.assertEqual(M.noise_only_stats([_no_row(hyp, -0.5)], "syllable", -0.8)["n_halluc"], 1, hyp)

    def test_gate_boundary(self):
        s = M.noise_only_stats([_no_row("아", -0.8), _no_row("어", -0.81)], "syllable", -0.8)
        self.assertAlmostEqual(s["gate_pass_rate"], 0.5)          # floor 와 같으면 통과

    def test_syllable_without_confidence(self):
        # 하이브리드 모델의 CTC 헤드: 음절 출력이지만 확신도가 없다 → 노출을 0% 로 적지 않는다
        s = M.noise_only_stats([_no_row("아", None), _no_row("", None)], "syllable", -0.8)
        self.assertEqual(s["n_halluc"], 1)
        self.assertIsNone(s["app_exposed_rate"])
        self.assertIsNone(s["margin"])
        s = M.noise_only_stats([_no_row("", None)], "syllable", -0.8)
        self.assertEqual(s["app_exposed_rate"], 0.0)

    def test_allow_first_eot(self):
        # 첫 토큰 종료를 허용하면: EOT 가 1순위였던 클립은 빈 출력, 나머지는 출력이 같고 확신도만 다시 정규화한 값
        rows = [dict(_no_row("뭐지?", -0.5), first_eot=True, p_eot=0.99, avg_logprob_eot=None),
                dict(_no_row(".", -0.3), first_eot=True, p_eot=0.98, avg_logprob_eot=None),
                dict(_no_row("아", -0.7), first_eot=False, p_eot=0.30, avg_logprob_eot=-0.9)]
        banned = M.noise_only_stats(rows, "syllable", -0.8)
        self.assertEqual((banned["n_halluc"], banned["gate_pass_rate"]), (2, 1.0))
        alt = M.allow_first_eot(rows)
        s = M.noise_only_stats(alt, "syllable", -0.8)
        self.assertEqual((s["n"], s["n_halluc"], s["app_exposed_rate"]), (3, 1, 0.0))
        self.assertAlmostEqual(s["avg_logprob_when_halluc"], -0.9)
        self.assertEqual(rows[0]["hyp"], "뭐지?")                  # 원래 행은 바꾸지 않는다

    def test_allow_first_eot_needs_every_row(self):
        # 판정이 없는 행(CTC 출력, 옛 rows)이 있으면 0% 로 적지 않고 '없음'으로 둔다
        self.assertIsNone(M.allow_first_eot([]))
        self.assertIsNone(M.allow_first_eot([_no_row("아", -0.5)]))
        self.assertIsNone(M.allow_first_eot([dict(_no_row("", None), first_eot=True), _no_row("아", -0.5)]))

    def test_ctc_uses_mapped_jamo_count(self):
        rows = [{"hyp": "ㅏ", "n_out": 1, "avg_logprob": None},
                {"hyp": "ㄱ ㅏ", "n_out": 2, "avg_logprob": None},
                {"hyp": "|", "n_out": 0, "avg_logprob": None}]
        s = M.noise_only_stats(rows, "jamo", -0.8)
        self.assertEqual(s["n_halluc"], 2)
        self.assertAlmostEqual(s["halluc_rate_legacy"], 1 / 3)
        self.assertNotIn("margin", s)


class TestFallback(unittest.TestCase):
    """앱(WhisperKit)과 같은 압축률 폴백."""

    LOOP, OK_ = [11, 22, 33] * 60, list(range(1000, 1040))

    def run_with(self, by_temp):
        calls = []

        def decode(temp):
            calls.append(temp)
            return {"tokens": by_temp.get(temp, self.LOOP), "temp": temp}
        return calls, M.decode_with_fallback(decode, M.FALLBACK["threshold"], M.FALLBACK["temperatures"])

    def test_ratio(self):
        self.assertEqual(M.token_compression_ratio([]), 0.0)
        self.assertLess(M.token_compression_ratio(self.OK_), M.FALLBACK["threshold"])
        self.assertGreater(M.token_compression_ratio(self.LOOP), M.FALLBACK["threshold"])

    def test_normal_output_is_decoded_once(self):
        calls, (out, first, tries, _) = self.run_with({0.0: self.OK_})
        self.assertEqual((calls, tries), ([0.0], 0))
        self.assertIs(out, first)

    def test_empty_output_is_kept(self):
        self.assertEqual(self.run_with({0.0: []})[0], [0.0])        # '말 없음' 을 다시 풀지 않는다

    def test_stops_at_first_good_temperature(self):
        calls, (out, first, tries, ratio) = self.run_with({0.4: self.OK_})
        self.assertEqual((calls, tries), ([0.0, 0.2, 0.4], 2))
        self.assertEqual((out["temp"], first["temp"]), (0.4, 0.0))
        self.assertLessEqual(ratio, M.FALLBACK["threshold"])

    def test_keeps_last_result_when_all_loop(self):
        calls, (out, _, tries, ratio) = self.run_with({})
        self.assertEqual((calls, tries, out["temp"]), ([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], 5, 1.0))
        self.assertGreater(ratio, M.FALLBACK["threshold"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""
CTC 자모 어휘 단위 테스트 (ctc_jamo.py)
=======================================
torch·numpy 없이 돈다(편집 PC 에서도 실행 가능).

실행:  python test_ctc_jamo.py
"""

import random
import unittest

import ctc_jamo as J
import v2_metrics as M


def ids_of(*tokens):
    return [J.TOKEN2ID[t] for t in tokens]


class TestVocab(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(J.VOCAB_SIZE, 69)
        self.assertEqual(J.BLANK_ID, 0)
        self.assertEqual(J.SPACE_ID, 1)
        self.assertEqual(J.VOCAB[2], "ㄱ")
        self.assertEqual(J.VOCAB[-1], "_ㅎ")
        self.assertIn("ㅇ", J.TOKEN2ID)          # 초성 ㅇ 도 토큰
        self.assertIn("_ㅇ", J.TOKEN2ID)         # 종성 ㅇ 은 따로
        self.assertIn("_ㄺ", J.TOKEN2ID)         # 겹받침은 한 토큰
        self.assertNotIn("ㄳ", J.TOKEN2ID)       # 겹받침은 초성 자리에 없다

    def test_vocab_matches_l2_layer(self):
        # 평가 L2 토큰이 모두 어휘 안에 있어야 CTC 출력을 변환 없이 L2 로 채점할 수 있다
        for code in range(0xAC00, 0xD7A4):
            for t in M.l2_tokens(chr(code)):
                self.assertIn(t, J.TOKEN2ID, chr(code))

    def test_signature_stable(self):
        self.assertEqual(J.vocab_signature(), J.vocab_signature())
        self.assertEqual(len(J.vocab_signature()), 16)


class TestEncode(unittest.TestCase):
    def test_example(self):
        toks, dropped = J.text_to_tokens("먹어 봐")
        self.assertEqual(toks, ["ㅁ", "ㅓ", "_ㄱ", "ㅇ", "ㅓ", "|", "ㅂ", "ㅘ"])
        self.assertEqual(dropped, 0)

    def test_liaison_differs(self):
        # 연음 차이가 타깃에 남는다 (L2 와 같은 성질)
        self.assertNotEqual(J.text_to_tokens("먹어")[0], J.text_to_tokens("머거")[0])

    def test_drops_non_hangul_and_counts(self):
        toks, dropped = J.text_to_tokens("  가,  나? 3 ")
        self.assertEqual(toks, ["ㄱ", "ㅏ", "|", "ㄴ", "ㅏ"])
        self.assertEqual(dropped, 3)              # ',' '?' '3' — 숫자뿐인 어절은 통째로 빠짐

    def test_empty(self):
        self.assertEqual(J.encode(""), ([], 0))
        self.assertEqual(J.encode("   "), ([], 0))

    def test_nfd_input(self):
        import unicodedata
        self.assertEqual(J.encode(unicodedata.normalize("NFD", "같이")), J.encode("같이"))

    def test_min_frames(self):
        self.assertEqual(J.min_frames(ids_of("ㄱ", "ㅏ")), 2)
        # 가가 → ㄱ ㅏ ㄱ ㅏ (연달은 반복 없음), 아아 → ㅇ ㅏ ㅇ ㅏ
        self.assertEqual(J.min_frames(J.encode("가가")[0]), 4)
        # '앙앙' 은 ㅇ ㅏ _ㅇ ㅇ ㅏ _ㅇ — 반복 없음. 반복 예시는 직접 만든다
        self.assertEqual(J.min_frames(ids_of("ㄱ", "ㄱ", "ㄱ")), 5)


class TestFrames(unittest.TestCase):
    def test_encoder_frames(self):
        self.assertEqual(J.encoder_frames(30 * 16000), 1500)
        self.assertEqual(J.encoder_frames(40 * 16000), 1500)       # 30초 창에서 잘림
        self.assertEqual(J.encoder_frames(16000), 50)               # 20 ms 프레임
        self.assertEqual(J.encoder_frames(161), 1)                  # mel 2 → 1
        self.assertEqual(J.encoder_frames(321), 2)                  # mel 3 → 2
        self.assertEqual(J.encoder_frames(1), 1)
        self.assertEqual(J.encoder_frames(0), 1)

    def test_resample(self):
        self.assertEqual(J.encoder_frames(44100, sr=44100), 50)


class TestDecode(unittest.TestCase):
    def test_collapse(self):
        b, s = J.BLANK_ID, J.SPACE_ID
        g, a = J.TOKEN2ID["ㄱ"], J.TOKEN2ID["ㅏ"]
        self.assertEqual(J.collapse([b, g, g, b, a, a, b]), ["ㄱ", "ㅏ"])
        self.assertEqual(J.collapse([g, b, g]), ["ㄱ", "ㄱ"])          # blank 사이의 반복은 살린다
        self.assertEqual(J.collapse([s, g, a, s, s, b, s, g, a, s]), ["ㄱ", "ㅏ", "|", "ㄱ", "ㅏ"])
        self.assertEqual(J.collapse([]), [])

    def test_well_formed_roundtrip(self):
        for text in ("먹어 봐", "닭볶음탕", "가치 해볼까", "아", "앙 앙", "읽었다 않아"):
            toks, _ = J.text_to_tokens(text)
            self.assertEqual(J.tokens_to_text(toks), (text, 0))

    def test_random_roundtrip(self):
        rng = random.Random(0)
        for _ in range(500):
            words = ["".join(chr(rng.randrange(0xAC00, 0xD7A4)) for _ in range(rng.randint(1, 5)))
                     for _ in range(rng.randint(1, 4))]
            text = " ".join(words)
            ids, _ = J.encode(text)
            # 프레임 열 흉내: 토큰마다 1~3 프레임, 사이사이 blank
            frames = []
            for i in ids:
                frames.extend([i] * rng.randint(1, 3))
                frames.append(J.BLANK_ID)
            out, toks, stray = J.decode(frames)
            self.assertEqual((out, stray), (text, 0))
            self.assertEqual(M.l2_tokens(out), [t for t in toks if t != J.SPACE])

    def test_stray_tokens(self):
        # 초성만 / 중성만 / 앞 음절 없는 종성은 낱자모로 남고 수를 센다
        self.assertEqual(J.tokens_to_text(["ㄱ"]), ("ㄱ", 1))
        self.assertEqual(J.tokens_to_text(["ㅏ"]), ("ㅏ", 1))
        self.assertEqual(J.tokens_to_text(["_ㄱ"]), ("ㄱ", 1))
        self.assertEqual(J.tokens_to_text(["ㄱ", "ㄴ", "ㅏ"]), ("ㄱ나", 1))
        self.assertEqual(J.tokens_to_text(["ㄱ", "ㅏ", "ㅏ"]), ("가ㅏ", 1))
        self.assertEqual(J.tokens_to_text(["ㄱ", "ㅏ", "_ㄴ", "_ㄴ"]), ("간ㄴ", 1))
        self.assertEqual(J.tokens_to_text(["ㄱ", "|", "ㅏ"]), ("ㄱ ㅏ", 2))
        # 낱자모는 평가 정규화에서 빠지고 '버린 출력'으로 센다
        text, _ = J.tokens_to_text(["ㄱ", "ㄴ", "ㅏ"])
        self.assertEqual(M.hangul_syllables(text), ["나"])
        self.assertEqual(M.count_nonhangul(text), 1)

    def test_unknown_token(self):
        with self.assertRaises(ValueError):
            J.tokens_to_text(["x"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

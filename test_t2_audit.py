"""
T2 라벨 노이즈 표본 청취 단위 테스트 (t2_audit.py) — torch 불필요, 편집 PC 에서도 돈다.

실행:  python test_t2_audit.py
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import t2_audit as A


def write_t2(d, n=60):
    rows = []
    for i in range(n):
        wav = d / f"w{i}.wav"
        wav.write_bytes(b"RIFF")
        rows.append({"id": f"t2_{i:05d}", "wav_path": str(wav), "label": "가티", "canonical": "가치",
                     "perturbations": [{"type": "consonant_sub", "subtype": "manner", "slot": "onset",
                                        "eojeol": 0, "char": 1, "syl": 1, "from": "ㅊ", "to": "ㅌ",
                                        "c_syl": "치", "r_syl": "티"}]})
    t2 = d / "T2.jsonl"
    t2.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    A.meta_path(t2).write_text(json.dumps({"testset": "T2", "recognizer": "slplab-mfa"}), encoding="utf-8")
    return t2


def fill(sheet, marks):
    with open(sheet, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r, m in zip(rows, marks):
        r[A.OX_COL] = m
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=A.SHEET_COLS)
        w.writeheader()
        w.writerows(rows)


class TestCI(unittest.TestCase):
    def test_known_values(self):
        lo, hi = A.clopper_pearson(1, 50)           # docs/model-v2-eval.md §8-7: 약 0.05%~10.6%
        self.assertAlmostEqual(lo, 0.000506, places=5)
        self.assertAlmostEqual(hi, 0.1065, places=3)
        lo, hi = A.clopper_pearson(5, 32)
        self.assertAlmostEqual(lo, 0.0528, places=3)
        self.assertAlmostEqual(hi, 0.3279, places=3)
        self.assertEqual(A.clopper_pearson(0, 20)[0], 0.0)
        self.assertEqual(A.clopper_pearson(20, 20)[1], 1.0)


class TestSheet(unittest.TestCase):
    def test_sheet_apply_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            t2 = write_t2(d)
            sheet = A.make_sheet(t2, n=50)
            self.assertEqual(len(list((d / "t2_audit").glob("*.wav"))), 50)
            with self.assertRaises(FileExistsError):        # 채운 시트를 덮어쓰지 않는다
                A.make_sheet(t2, n=50)
            fill(sheet, ["X"] * 5 + ["O"] * 43 + ["?", ""])
            audit = A.apply_sheet(t2, sheet)
            self.assertEqual((audit["o"], audit["x"], audit["unsure"], audit["n_judged"]), (43, 5, 2, 48))
            self.assertAlmostEqual(audit["noise_rate"], 5 / 48, places=4)
            meta = json.loads(A.meta_path(t2).read_text(encoding="utf-8"))
            self.assertEqual(meta["recognizer"], "slplab-mfa")        # 기존 메타 유지
            self.assertEqual(meta["audit"]["x"], 5)
            self.assertIn("5/48", A.format_audit(meta["audit"]))
            noted = A.apply_sheet(t2, sheet, note="시험 생성 음성")      # 표본의 한계는 요약에 함께 보인다
            self.assertIn("주의: 시험 생성 음성", A.format_audit(noted))

    def test_reuse_keeps_only_identical_audio(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "old").mkdir()
            (d / "new").mkdir()
            old_t2 = write_t2(d / "old")
            new_t2 = write_t2(d / "new")
            sheet = A.make_sheet(old_t2, n=50)
            fill(sheet, ["X"] * 4 + ["O"] * 46)
            ids = [r["id"] for r in csv.DictReader(open(sheet, encoding="utf-8-sig"))]
            for rid in ids[:20]:                              # 20개는 새 음성이 다르다
                (d / "new" / f"w{int(rid.split('_')[1])}.wav").write_bytes(b"RIFF-other")
            new_sheet, st = A.reuse_sheet(new_t2, old_t2, sheet)
            self.assertEqual((st["total"], st["kept"], st["again"], st["label_changed"]), (50, 30, 20, 0))
            rows = list(csv.DictReader(open(new_sheet, encoding="utf-8-sig")))
            self.assertTrue(all(r[A.OX_COL] == "" for r in rows[:20]))
            self.assertTrue(all(r[A.OX_COL] == "O" for r in rows[20:]))   # X 4개는 달라진 쪽
            self.assertEqual(len(list(new_sheet.parent.glob("*.wav"))), 20)
            fill(new_sheet, ["X"] + ["O"] * 49)
            self.assertEqual(A.apply_sheet(new_t2, new_sheet)["x"], 1)

    def test_same_seed_same_sample(self):
        rows = [{"id": f"t2_{i:05d}"} for i in range(100)]
        self.assertEqual([r["id"] for r in A.sample_rows(rows, 50)],
                         [r["id"] for r in A.sample_rows(list(reversed(rows)), 50)])

    def test_rejects_wrong_or_thin_sheet(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            t2 = write_t2(d)
            sheet = A.make_sheet(t2, n=50)
            fill(sheet, ["O"] * 10)                          # 판정 10개뿐
            with self.assertRaises(ValueError):
                A.apply_sheet(t2, sheet)
            other = d / "other"
            other.mkdir()
            t2b = write_t2(other, n=5)                       # 다른 T2 에 이 시트를 적용
            fill(sheet, ["O"] * 50)
            with self.assertRaises(ValueError):
                A.apply_sheet(t2b, sheet)


if __name__ == "__main__":
    unittest.main(verbosity=1)

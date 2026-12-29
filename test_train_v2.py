"""
model-v2 B 단계 학습 코드 테스트 (v2_mix.py, train_v2.py) — docs/model-v2-b-plan.md §3-5
=====================================================================================
CPU 에서 돈다. 내려받기 없음. TestMix·TestMetrics 는 torch 도 필요 없다.
TestTrainer 는 작은 무작위 Whisper 로 실제 Trainer(학습·평가·저장·best 선택·이어 학습)를 돌린다.
토크나이저는 리포의 best_model_vocab_e/best 를 쓴다.

실행:  python test_train_v2.py            (일부만: python test_train_v2.py TestMix)
"""

import json
import os
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

# torch 2.6 이상은 transformers 4.46.3 이 저장한 rng_state 를 기본값으로 못 읽는다(이어 학습 실패).
# 학습 환경은 torch 2.5.1 로 고정한다(docs/local-setup.md). 여기서는 테스트가 만든 파일이라 허용한다.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import v2_mix as M
from v2_metrics import l2_tokens

ROOT = Path(__file__).resolve().parent
TOKENIZER_DIR = ROOT / "best_model_vocab_e" / "best"


def rec(label, canonical="", label_type="g2p", source="z", wav="x.wav", dur=1.0):
    return {"wav_path": wav, "transcript": label, "label": label, "canonical": canonical,
            "label_type": label_type, "source": source, "duration": dur}


class TestMix(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(M.parse_mix("A=5, B2=2"), {"A": 5, "B2": 2})
        self.assertEqual(M.parse_mix(""), {})
        for bad in ("A", "A=0", "A=1.5", "A=-1", "A=1,A=2"):
            with self.assertRaises(ValueError, msg=bad):
                M.parse_mix(bad)
        self.assertEqual(M.parse_group_sources("A=z,A=data/k,B2=r"), [("A", "z"), ("A", "data/k"), ("B2", "r")])
        for bad in ("zeroth", "zeroth=1"):                 # 경로=배수 방식을 섞어 쓴 경우
            with self.assertRaises(ValueError, msg=bad):
                M.parse_group_sources(bad)

    def test_ratio_exact_in_every_block(self):
        s = M.mix_schedule({"A": 100, "B2": 10}, {"A": 5, "B2": 2}, 7 * 50, seed=1)
        for i in range(0, len(s), 7):
            self.assertEqual(Counter(g for g, _ in s[i:i + 7]), {"A": 5, "B2": 2})

    def test_no_repeat_within_pass(self):
        s = M.mix_schedule({"A": 30, "B2": 9}, {"A": 5, "B2": 2}, 700, seed=2)
        for g, n in (("A", 30), ("B2", 9)):
            ids = [i for gg, i in s if gg == g]
            for k in range(0, len(ids) - n + 1, n):
                self.assertEqual(sorted(ids[k:k + n]), list(range(n)))
            self.assertNotEqual(ids[:n], ids[n:2 * n])     # 바퀴마다 순서가 다르다

    def test_within_group_proportional_and_deterministic(self):
        # 그룹 A = 소스 z 30개 + k 70개 → 3:7
        s = M.mix_schedule({"A": 100, "B2": 5}, {"A": 5, "B2": 2}, 14000, seed=3)
        a = [i for g, i in s if g == "A"]
        self.assertAlmostEqual(sum(i < 30 for i in a) / len(a), 0.3, places=6)
        self.assertEqual(s, M.mix_schedule({"A": 100, "B2": 5}, {"A": 5, "B2": 2}, 14000, seed=3))
        self.assertEqual(len(M.mix_schedule({"A": 9}, {"A": 5}, 13, seed=0)), 13)

    def test_group_mismatch_or_empty(self):
        with self.assertRaises(ValueError):
            M.mix_schedule({"A": 3}, {"A": 5, "B2": 2}, 10, 0)
        with self.assertRaises(ValueError):
            M.mix_schedule({"A": 3, "B2": 0}, {"A": 5, "B2": 2}, 10, 0)

    def test_neighbors_same_source_no_duplicate(self):
        rs = [rec("가", source="ab"[i % 2], wav=f"{i % 6}.wav") for i in range(12)]
        nb = M.SameSourceNeighbors(rs)
        for i in range(len(rs)):
            c = nb.candidates(i, 8)
            self.assertEqual(c[0], i)
            self.assertEqual({rs[j]["source"] for j in c}, {rs[i]["source"]})
            wavs = [rs[j]["wav_path"] for j in c]
            self.assertEqual(len(wavs), len(set(wavs)))


class TestMetrics(unittest.TestCase):
    B2 = [rec("가티", "가치", "synthetic_asheard"), rec("바", "밥", "synthetic_asheard")]

    def test_preserve_and_conceal(self):
        m = M.val_metrics(self.B2, ["가티", "밥"], [l2_tokens("가치"), l2_tokens("바")])
        self.assertEqual(m["n_sites"], 2)
        self.assertEqual((m["preserved_dec"], m["concealed_dec"]), (0.5, 0.5))
        self.assertEqual((m["preserved_ctc"], m["concealed_ctc"]), (0.5, 0.5))

    def test_clean_set_has_no_sites_and_cer(self):
        m = M.val_metrics([rec("머거 봐", "머거 봐")], ["머거 바"], [l2_tokens("머거") + ["|"] + l2_tokens("봐")])
        self.assertNotIn("n_sites", m)
        self.assertAlmostEqual(m["cer_dec"], 1 / 4)
        self.assertEqual(m["jer_l2_ctc"], 0)
        self.assertNotIn("jer_l2_ctc", M.val_metrics([rec("가")], ["가"]))

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            M.val_metrics(self.B2, ["가티"])

    def test_select_score(self):
        kw = dict(cer_base=0.0071, cer_margin=0.005)
        self.assertAlmostEqual(M.select_score(0.6, 0.0120, **kw), 0.4)
        self.assertLess(M.select_score(0.6, 0.01, **kw), M.select_score(0.5, 0.0, **kw))    # 보존율이 높은 쪽
        # 보존 100% 라도 제약을 넘으면 보존 0% 보다 뒤로 간다
        self.assertGreater(M.select_score(1.0, 0.0122, **kw), M.select_score(0.0, 0.0120, **kw))


class TestLoader(unittest.TestCase):
    def load(self, rows, legacy=False, meta=None):
        import train_v2 as T
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "train.jsonl"
            p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
            if meta is not None:
                (Path(d) / "prep_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            return T.load_source(p, legacy, lambda texts, _: {t: "지투피" for t in texts})

    def test_only_g2p_is_regenerated(self):
        rows = [dict(rec("옛라벨"), transcript="문장")] + [
            rec("가티", "가치", lt) for lt in ("synthetic_asheard", "human_asheard", "pseudo")]
        out, st, _ = self.load(rows)
        self.assertEqual([r["label"] for r in out], ["지투피", "가티", "가티", "가티"])
        self.assertEqual(out[1]["canonical"], "가치")
        self.assertEqual(st["label_type:synthetic_asheard"], 1)

    def test_missing_or_unknown_label_type(self):
        r = rec("가나")
        del r["label_type"]
        with self.assertRaises(SystemExit):
            self.load([r])
        self.assertEqual(self.load([r], legacy=True)[0][0]["label"], "지투피")
        with self.assertRaises(SystemExit):
            self.load([rec("가나", label_type="other")])

    def test_kspon_guard(self):
        r = rec("가나", source="kspon")
        for meta in (None, {"drop_markers": ["u/"]}):
            with self.assertRaises(SystemExit):
                self.load([r], meta=meta)
        self.assertEqual(len(self.load([r], meta={"drop_markers": ["*", "u/"]})[0]), 1)

    def test_longform_stays_in_source(self):
        import numpy as np
        import train_v2 as T
        rs = [rec("에이" if i % 2 else "비", source="ab"[i % 2], wav=f"{i}.wav") for i in range(40)]
        ds = T.V2Dataset(rs, None, longform_prob=1.0, longform_window_sec=30.0)
        ds._load = lambda r: np.zeros(16000 * 3, dtype=np.float32)
        random.seed(0)
        for i in range(40):
            _, label = ds._build_longform(i)
            self.assertGreater(len(label.split()), 1)
            self.assertEqual(set(label.split()), {rs[i]["label"]})

    def test_cer_base_from_init_model(self):
        import train_v2 as T
        with tempfile.TemporaryDirectory() as d:
            a = SimpleNamespace(select_cer_base=None, init_model=d)
            with self.assertRaises(SystemExit):
                T.resolve_cer_base(a)
            (Path(d) / "train_v2_meta.json").write_text('{"best": {"zeroth_cer_dec": 0.008}}', encoding="utf-8")
            self.assertEqual(T.resolve_cer_base(a), 0.008)
            a.select_cer_base = 0.01
            self.assertEqual(T.resolve_cer_base(a), 0.01)


@unittest.skipUnless((TOKENIZER_DIR / "vocab.json").exists(), "토크나이저 폴더 없음")
class TestTrainer(unittest.TestCase):
    """실제 Seq2SeqTrainer 로 끝까지. 손실·지표 값이 아니라 배선을 본다."""

    @classmethod
    def setUpClass(cls):
        import numpy as np
        import soundfile as sf
        import torch
        from transformers import GenerationConfig, WhisperConfig, WhisperProcessor
        import train_v2 as T
        import whisper_ctc as W
        cls.T, cls.W, cls.torch = T, W, torch
        cls.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        cls.wavs = []
        for i in range(12):
            p = Path(cls.tmp.name) / f"{i}.wav"
            sf.write(str(p), rng.normal(0, 0.1, 16000 + 800 * i).astype("float32"), 16000)
            cls.wavs.append(str(p))
        cls.proc = WhisperProcessor.from_pretrained(str(TOKENIZER_DIR), language="ko", task="transcribe")
        cls.cfg = WhisperConfig(
            vocab_size=len(cls.proc.tokenizer), d_model=16, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16,
            max_target_positions=64, decoder_start_token_id=50258, pad_token_id=50257, bos_token_id=50257,
            eos_token_id=50257, begin_suppress_tokens=None, suppress_tokens=None)
        cls.gen = GenerationConfig.from_pretrained(str(TOKENIZER_DIR))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def args(self, out, **k):
        a = dict(output_dir=out, batch_size=2, grad_accum=2, num_epochs=1, max_steps=4, lr=1e-3, warmup_ratio=0.0,
                 precision="fp32", grad_ckpt=True, gen_max_length=12, logging_steps=1, best_metric="eval_select",
                 save_total_limit=2, num_workers=0, seed=0, early_stopping_patience=5, mix="A=5,B2=2",
                 select_cer_base=0.0, select_cer_margin=0.005, ctc_weight=0.3, ctc_dropout=0.0,
                 mask_time_prob=0.05, mask_feature_prob=0.05)
        a.update(k)
        return SimpleNamespace(**a)

    def build(self, out, two_val=True, **k):
        T = self.T
        a = self.args(out, **k)
        self.torch.manual_seed(0)
        model = self.W.WhisperCTC(self.cfg)
        model.generation_config = self.gen
        T.configure_model(model, self.proc, a)
        w = self.wavs
        pool = {"A": [rec("머거 봐", source="z", wav=w[i]) for i in range(4)],
                "B2": [rec("가티", "가치", "synthetic_asheard", "synth_mispron", w[i]) for i in (4, 5)]}
        sched = M.mix_schedule({g: len(v) for g, v in pool.items()}, {"A": 5, "B2": 2}, 16, 0)
        self.seen = []
        outer = self

        class Rec(T.V2Dataset):
            def __getitem__(self, i):
                outer.seen.append(i)
                return super().__getitem__(i)

        train = Rec([pool[g][i] for g, i in sched], self.proc)
        # 셋 크기(3)가 배치(2)로 나누어지지 않는 경우를 일부러 넣는다
        vals = [("zeroth", T.V2Dataset([rec("머거 봐", "머거 봐", wav=w[i]) for i in (6, 7, 8)], self.proc))]
        if two_val:
            vals.append(("b2", T.V2Dataset([rec("가티", "가치", "synthetic_asheard", "synth_mispron", w[i])
                                            for i in (9, 10, 11)], self.proc)))
        return T.build_trainer(model, self.proc, a, train, vals, eval_steps=2, use_cpu=True)

    def test_mixed_run_select_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            tr = self.build(d)
            tr.train()
            self.assertEqual(self.seen, list(range(16)))   # 비율 순서 그대로, 한 번씩
            evals = [h for h in tr.state.log_history if "eval_loss" in h]
            self.assertEqual([h["step"] for h in evals], [2, 4])
            for key in ("eval_loss_ce", "eval_loss_ctc", "eval_cer", "eval_zeroth_cer_dec", "eval_zeroth_jer_l2_ctc",
                        "eval_zeroth_loss_ce", "eval_b2_loss_ce", "eval_b2_concealed_dec", "eval_b2_preserved_ctc",
                        "eval_select"):
                self.assertIn(key, evals[0])
            self.assertEqual(evals[0]["eval_loss_ce"], evals[0]["eval_zeroth_loss_ce"])
            self.assertEqual(evals[0]["eval_b2_n_sites"], 3)
            # 무작위 모델은 CER 제약(0.005)을 넘으므로 1 + CER
            self.assertAlmostEqual(evals[0]["eval_select"], 1 + evals[0]["eval_zeroth_cer_dec"])
            self.assertAlmostEqual(tr.state.best_metric, min(h["eval_select"] for h in evals))
            self.assertTrue(all("loss_ce" in h for h in tr.state.log_history if "loss" in h))

            tr2 = self.build(d)
            tr2.train(resume_from_checkpoint=str(Path(d) / "checkpoint-2"))
            self.assertEqual(tr2.state.global_step, 4)
            self.assertEqual(self.seen, list(range(8, 16)))     # 이어 학습은 남은 절반만 읽는다

    def test_a_stage_lambda0(self):
        """A-λ0: 섞기 있음, 검증셋 하나, best=eval_loss_ce, CTC 지표 없음."""
        with tempfile.TemporaryDirectory() as d:
            tr = self.build(d, two_val=False, mix="", best_metric="eval_loss_ce", ctc_weight=0.0, max_steps=2)
            tr.train()
            self.assertNotEqual(self.seen, sorted(self.seen))
            h = [x for x in tr.state.log_history if "eval_loss" in x][0]
            self.assertNotIn("eval_zeroth_jer_l2_ctc", h)
            self.assertNotIn("eval_select", h)
            self.assertAlmostEqual(h["eval_loss_ce"], h["eval_loss"], places=4)
            self.assertEqual(tr.state.best_metric, h["eval_loss_ce"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

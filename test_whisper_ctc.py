"""
하이브리드 모델 단위 테스트 (whisper_ctc.py) — torch·transformers 필요 (학습 서버에서 실행)
==========================================================================================
작은 무작위 Whisper 설정으로 CPU 에서 몇 초 안에 돈다. 내려받기 없음.

  1. λ=0 이면 손실이 일반 Whisper 의 디코더 교차엔트로피와 같다
  2. λ>0 이면 (1−λ)·CE + λ·CTC 이고, CTC 헤드·인코더에 기울기가 흐른다
  3. CTC 입력 길이는 실제 길이만 쓴다 (패딩 프레임 내용이 손실에 영향 없음)
  4. 빈 타깃(소음만 클립)도 유한한 손실
  5. 내보낸 폴더를 일반 WhisperForConditionalGeneration 으로 읽으면 출력이 같고,
     CTC 헤드는 별도 파일에서 그대로 복원된다 (config.architectures 도 일반 Whisper)
  6. generate 가 CTC 키를 무시한다

실행:  PYTHONNOUSERSITE=1 python test_whisper_ctc.py
"""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

import ctc_jamo as J
import whisper_ctc as W


def tiny_config():
    return WhisperConfig(
        vocab_size=120, num_mel_bins=80, d_model=32,
        encoder_layers=1, encoder_attention_heads=2, decoder_layers=1, decoder_attention_heads=2,
        encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=1500, max_target_positions=64,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=3,
        begin_suppress_tokens=None, suppress_tokens=None,
    )


def batch(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(b, 80, 3000, generator=g)
    labels = torch.randint(4, 120, (b, 7), generator=g)
    if b > 1:
        labels[1, 5:] = -100
    texts = ["먹어 봐", "가"][:b]
    enc = [J.encode(t)[0] for t in texts]
    tl = torch.tensor([len(e) for e in enc])
    tg = torch.zeros(b, int(tl.max()), dtype=torch.long)
    for i, e in enumerate(enc):
        tg[i, :len(e)] = torch.tensor(e)
    il = torch.tensor([J.encoder_frames(16000 * 2), J.encoder_frames(16000)])[:b]
    return dict(input_features=feats, labels=labels, ctc_targets=tg,
                ctc_target_lengths=tl, ctc_input_lengths=il)


class TestWhisperCTC(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = tiny_config()
        self.model = W.WhisperCTC(self.cfg).eval()

    def test_lambda0_equals_plain(self):
        plain = WhisperForConditionalGeneration(self.cfg).eval()
        sd = {k: v for k, v in self.model.state_dict().items() if not k.startswith("ctc_head.")}
        plain.load_state_dict(sd)
        b = batch()
        self.model.set_ctc(0.0)
        with torch.no_grad():
            l_h = self.model(**b).loss
            l_p = plain(input_features=b["input_features"], labels=b["labels"]).loss
        self.assertTrue(torch.allclose(l_h, l_p), (l_h, l_p))
        self.assertNotIn("loss_ctc", self.model.pop_loss_parts("eval"))

    def test_mixed_loss_and_grads(self):
        b = batch()
        self.model.set_ctc(0.3, dropout=0.0)
        self.model.train()
        out = self.model(**b)
        parts = self.model.pop_loss_parts("train")
        expect = 0.7 * parts["loss_ce"] + 0.3 * parts["loss_ctc"]
        self.assertAlmostEqual(float(out.loss), expect, places=4)
        out.loss.backward()
        self.assertIsNotNone(self.model.ctc_head.weight.grad)
        self.assertGreater(float(self.model.ctc_head.weight.grad.abs().sum()), 0)
        self.assertGreater(float(self.model.model.encoder.layers[0].fc1.weight.grad.abs().sum()), 0)

    def test_ctc_uses_real_length_only(self):
        self.model.set_ctc(1.0, dropout=0.0)
        b = batch()
        enc = torch.randn(2, 1500, self.cfg.d_model)
        l1 = self.model.ctc_loss(enc, b["ctc_targets"], b["ctc_target_lengths"], b["ctc_input_lengths"])
        enc2 = enc.clone()
        enc2[:, 200:] = torch.randn(2, 1300, self.cfg.d_model) * 50     # 실제 길이(≤100) 밖만 바꿈
        l2 = self.model.ctc_loss(enc2, b["ctc_targets"], b["ctc_target_lengths"], b["ctc_input_lengths"])
        self.assertTrue(torch.allclose(l1, l2))

    def test_ctc_ignores_padding_inside_batch(self):
        """배치 안 짧은 샘플의 패딩 프레임(자기 길이 ~ 배치 최대 길이)도 손실에 들어가지 않는다."""
        self.model.set_ctc(1.0, dropout=0.0)
        b = batch()
        short, longest = b["ctc_input_lengths"][1].item(), b["ctc_input_lengths"].max().item()
        self.assertLess(short, longest)
        enc = torch.randn(2, 1500, self.cfg.d_model)
        a = (b["ctc_targets"], b["ctc_target_lengths"], b["ctc_input_lengths"])
        l1 = self.model.ctc_loss(enc, *a)
        enc2 = enc.clone()
        enc2[1, short:longest] = torch.randn(longest - short, self.cfg.d_model) * 50
        self.assertTrue(torch.allclose(l1, self.model.ctc_loss(enc2, *a)))
        enc2[1, short - 1] += 50                                         # 자기 길이 안을 바꾸면 달라진다
        self.assertFalse(torch.allclose(l1, self.model.ctc_loss(enc2, *a)))

    def test_empty_target_finite(self):
        self.model.set_ctc(0.5, dropout=0.0)
        enc = torch.randn(1, 1500, self.cfg.d_model)
        loss = self.model.ctc_loss(enc, torch.zeros(1, 1, dtype=torch.long), torch.tensor([0]),
                                   torch.tensor([400]))
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0)

    def test_missing_targets_raises(self):
        self.model.set_ctc(0.3)
        b = batch()
        with self.assertRaises(ValueError):
            self.model(input_features=b["input_features"], labels=b["labels"])

    def test_export_roundtrip(self):
        self.model.set_ctc(0.3, dropout=0.1)
        with tempfile.TemporaryDirectory() as d:
            W.export_hybrid(self.model, d, extra={"note": "test"})
            cfg = json.loads((Path(d) / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["architectures"], ["WhisperForConditionalGeneration"])
            sd_keys = set()
            from safetensors import safe_open
            with safe_open(str(Path(d) / "model.safetensors"), "pt") as f:
                sd_keys = set(f.keys())
            self.assertFalse(any(k.startswith("ctc_head") for k in sd_keys))

            plain = WhisperForConditionalGeneration.from_pretrained(d).eval()
            b = batch()
            with torch.no_grad():
                lp = plain(input_features=b["input_features"], labels=b["labels"]).logits
                self.model.set_ctc(0.0)
                lh = self.model(input_features=b["input_features"], labels=b["labels"]).logits
            self.assertTrue(torch.allclose(lp, lh, atol=1e-5))

            back, meta = W.load_hybrid(d)
            self.assertEqual(meta["note"], "test")
            self.assertEqual(meta["vocab_signature"], J.vocab_signature())
            self.assertAlmostEqual(meta["ctc_weight"], 0.3)
            self.assertTrue(torch.equal(back.ctc_head.weight, self.model.ctc_head.weight))
            self.assertTrue(torch.equal(back.ctc_head.bias, self.model.ctc_head.bias))

    def test_vocab_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            W.export_hybrid(self.model, d)
            p = Path(d) / W.HEAD_META
            meta = json.loads(p.read_text(encoding="utf-8"))
            meta["vocab_signature"] = "0" * 16
            p.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                W.load_hybrid(d)

    def test_generate_ignores_ctc_keys(self):
        from unittest import mock
        b = batch(1)
        with mock.patch.object(WhisperForConditionalGeneration, "generate",
                               side_effect=lambda *a, **k: sorted(k)) as g:
            keys = self.model.generate(**b, max_new_tokens=4)
        g.assert_called_once()
        self.assertEqual(keys, ["input_features", "labels", "max_new_tokens"])

    def test_ctc_greedy_runs(self):
        feats = torch.randn(1, 80, 3000)
        text, toks, stray, n = self.model.ctc_greedy(feats, 16000)
        self.assertEqual(n, 50)
        self.assertIsInstance(text, str)


if __name__ == "__main__":
    unittest.main(verbosity=2)

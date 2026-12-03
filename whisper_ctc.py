"""
whisper_ctc.py — Whisper + CTC 자모 헤드 (model-v2 하이브리드 모델)
===================================================================
docs/model-v2-plan.md §4 구현 조건:
  - 손실 = (1−λ)·디코더 교차엔트로피 + λ·CTC. λ 는 인자(ctc_weight). λ=0 이면 현행 구조와 같다.
  - CTC 입력 길이는 30초 패딩이 아니라 실제 오디오 길이의 프레임 수(ctc_jamo.encoder_frames).
  - CTC 타깃은 label 의 초·중·종 구분 자모열(ctc_jamo, 평가 L2 와 같은 토큰).
  - 체크포인트는 표준 Whisper 형식, CTC 헤드는 별도 파일 → 변환 스크립트가 그대로 동작한다.

구조: 인코더 마지막 은닉(encoder_last_hidden_state, 20 ms 프레임) → Dropout → Linear(d_model → 69).
인코더 출력은 Whisper 가 이미 마지막 LayerNorm 을 거친 값이라 헤드에 정규화를 더하지 않는다.

내보낸 폴더 (export_hybrid):
  config.json, generation_config.json, model.safetensors   표준 WhisperForConditionalGeneration
  ctc_head.safetensors                                      {"weight": [69, d_model], "bias": [69]}
  ctc_head.json                                             어휘·지문·프레임 길이·λ 등
  (processor 파일)                                          tokenizer·feature extractor
"""

import copy
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WhisperForConditionalGeneration

import ctc_jamo as J

HEAD_WEIGHTS = "ctc_head.safetensors"
HEAD_META = "ctc_head.json"
HEAD_FORMAT = "whisper-ctc-jamo/1"

# transformers 4.46 WhisperForConditionalGeneration.forward 의 인자. **kwargs 를 받지 않도록
# 이름을 늘어놓는다 — forward 가 **kwargs 를 받으면 Trainer 가 num_items_in_batch 를 끼워 넣고
# 손실을 누적 스텝으로 나누지 않는다(버전에 따라 판정 방식이 다르다).
_WHISPER_ARGS = (
    "attention_mask", "decoder_input_ids", "decoder_attention_mask", "head_mask",
    "decoder_head_mask", "cross_attn_head_mask", "encoder_outputs", "past_key_values",
    "decoder_inputs_embeds", "decoder_position_ids", "use_cache", "output_attentions",
    "output_hidden_states", "cache_position",
)


class WhisperCTC(WhisperForConditionalGeneration):
    """Whisper + 인코더 위 CTC 자모 헤드. 학습 하이퍼파라미터(λ, 드롭아웃)는 생성 후 속성으로 준다."""

    def __init__(self, config):
        super().__init__(config)
        self.ctc_head = nn.Linear(config.d_model, J.VOCAB_SIZE)
        self.ctc_dropout = nn.Dropout(0.0)
        self.ctc_weight = 0.0
        self._init_weights(self.ctc_head)
        self._loss_parts = {}

    # ── 설정 ──
    def set_ctc(self, weight, dropout=0.1):
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"ctc_weight 는 0~1: {weight}")
        self.ctc_weight = float(weight)
        self.ctc_dropout.p = float(dropout)

    # ── 손실 구성요소 기록 (Trainer 로그용) ──
    def _accumulate(self, ce, ctc):
        mode = "train" if self.training else "eval"
        p = self._loss_parts.setdefault(mode, {"ce": 0.0, "ctc": 0.0, "n": 0, "n_ctc": 0})
        p["ce"] = p["ce"] + ce.detach().float()
        if ctc is not None:
            p["ctc"] = p["ctc"] + ctc.detach().float()
            p["n_ctc"] += 1
        p["n"] += 1

    def pop_loss_parts(self, mode):
        """마지막 호출 이후 순전파들의 평균 CE·CTC. 없으면 {}."""
        p = self._loss_parts.pop(mode, None)
        if not p or not p["n"]:
            return {}
        out = {"loss_ce": float(p["ce"]) / p["n"]}
        if p["n_ctc"]:
            out["loss_ctc"] = float(p["ctc"]) / p["n_ctc"]
        return out

    # ── CTC ──
    def ctc_logits(self, encoder_hidden, n_frames=None):
        """인코더 은닉 (B, T, d) → CTC 로짓 (B, T', V). n_frames 가 있으면 앞 T' 프레임만."""
        h = encoder_hidden if n_frames is None else encoder_hidden[:, :n_frames]
        return self.ctc_head(self.ctc_dropout(h))

    def ctc_loss(self, encoder_hidden, targets, target_lengths, input_lengths):
        t_max = int(input_lengths.max())
        logits = self.ctc_logits(encoder_hidden, t_max)
        log_probs = logits.float().log_softmax(-1).transpose(0, 1)        # (T, B, V), fp32
        return F.ctc_loss(log_probs, targets, input_lengths, target_lengths,
                          blank=J.BLANK_ID, reduction="mean", zero_infinity=True)

    def forward(self, input_features=None, labels=None, return_dict=None,
                ctc_targets=None, ctc_target_lengths=None, ctc_input_lengths=None,
                attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                head_mask=None, decoder_head_mask=None, cross_attn_head_mask=None,
                encoder_outputs=None, past_key_values=None, decoder_inputs_embeds=None,
                decoder_position_ids=None, use_cache=None, output_attentions=None,
                output_hidden_states=None, cache_position=None):
        local = locals()
        kw = {k: local[k] for k in _WHISPER_ARGS if local[k] is not None}
        out = super().forward(input_features=input_features, labels=labels, return_dict=True, **kw)

        if labels is not None and out.loss is not None:
            ce, ctc = out.loss, None
            if self.ctc_weight > 0:
                if ctc_targets is None:
                    raise ValueError("ctc_weight > 0 인데 배치에 ctc_targets 가 없다 (collator 확인)")
                ctc = self.ctc_loss(out.encoder_last_hidden_state, ctc_targets,
                                    ctc_target_lengths, ctc_input_lengths)
                out.loss = (1.0 - self.ctc_weight) * ce + self.ctc_weight * ctc
            self._accumulate(ce, ctc)
        return out if return_dict is not False else out.to_tuple()

    def generate(self, *args, ctc_targets=None, ctc_target_lengths=None, ctc_input_lengths=None, **kwargs):
        # Seq2SeqTrainer 가 평가 배치 전체를 generate 에 넘기므로 CTC 키를 걸러 낸다.
        return super().generate(*args, **kwargs)

    # ── 추론 ──
    @torch.no_grad()
    def ctc_greedy(self, input_features, n_samples):
        """한 발화의 greedy CTC 디코딩. input_features (1, 80, 3000), n_samples = 실제 오디오 샘플 수.
        반환: (음절 텍스트, 토큰열, 낱글자 수, 프레임 수)"""
        n = J.encoder_frames(n_samples)
        enc = self.model.encoder(input_features).last_hidden_state
        ids = self.ctc_logits(enc, n)[0].argmax(-1).tolist()
        text, toks, stray = J.decode(ids)
        return text, toks, stray, n


# ────────────────────────────────────────────
# 저장·불러오기
# ────────────────────────────────────────────
def head_meta(model, extra=None):
    meta = {
        "format": HEAD_FORMAT,
        "vocab": J.VOCAB,
        "vocab_signature": J.vocab_signature(),
        "blank_id": J.BLANK_ID,
        "space_id": J.SPACE_ID,
        "d_model": int(model.config.d_model),
        "input": "encoder_last_hidden_state (Whisper 인코더 마지막 LayerNorm 뒤)",
        "frame_ms": 20,
        "frames_from_samples": "ceil(ceil(n_samples / 160) / 2), 최대 1500",
        "ctc_weight": model.ctc_weight,
        "ctc_dropout": model.ctc_dropout.p,
    }
    meta.update(extra or {})
    return meta


def save_ctc_head(model, out_dir, extra=None):
    from safetensors.torch import save_file
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in model.ctc_head.state_dict().items()}
    save_file(sd, str(out_dir / HEAD_WEIGHTS))
    (out_dir / HEAD_META).write_text(json.dumps(head_meta(model, extra), ensure_ascii=False, indent=1),
                                     encoding="utf-8")


def export_hybrid(model, out_dir, processor=None, extra=None):
    """표준 Whisper 폴더 + CTC 헤드 파일. 표준 부분은 일반 WhisperForConditionalGeneration 으로
    다시 만들어 저장한다(config.architectures 가 하위 클래스 이름이 되지 않게)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(model.config)
    cfg.use_cache = True
    plain = WhisperForConditionalGeneration(cfg)
    sd = {k: v.detach().to("cpu") for k, v in model.state_dict().items() if not k.startswith("ctc_head.")}
    res = plain.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys, res
    plain.generation_config = copy.deepcopy(model.generation_config)
    plain.save_pretrained(str(out_dir), safe_serialization=True)
    if processor is not None:
        processor.save_pretrained(str(out_dir))
    save_ctc_head(model, out_dir, extra)
    del plain
    return out_dir


def read_head_meta(path):
    p = Path(path) / HEAD_META
    if not p.exists():
        return None
    meta = json.loads(p.read_text(encoding="utf-8"))
    if meta.get("vocab_signature") != J.vocab_signature() or meta.get("vocab") != J.VOCAB:
        raise ValueError(f"{p}: CTC 어휘가 지금 코드(ctc_jamo.py)와 다르다 "
                         f"(파일 {meta.get('vocab_signature')} / 코드 {J.vocab_signature()})")
    return meta


def load_ctc_head_into(model, path):
    """path 의 CTC 헤드를 model.ctc_head 에 싣는다. 파일이 없으면 None (헤드는 새로 초기화된 상태)."""
    meta = read_head_meta(path)
    if meta is None:
        return None
    from safetensors.torch import load_file
    sd = load_file(str(Path(path) / HEAD_WEIGHTS))
    model.ctc_head.load_state_dict(sd, strict=True)
    return meta


def load_hybrid(path, **kw):
    """하이브리드 체크포인트(또는 일반 Whisper) → WhisperCTC. 반환: (모델, 헤드 메타 또는 None)."""
    model = WhisperCTC.from_pretrained(str(path), **kw)
    meta = load_ctc_head_into(model, path) if Path(str(path)).is_dir() else None
    return model, meta

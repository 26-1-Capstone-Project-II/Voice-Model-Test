"""
train_v2.py — model-v2 학습 (whisper-small + CTC 자모 헤드, 전체 미세조정)
=========================================================================
기준: docs/model-v2-plan.md §4(모델)·§5(학습 단계), 사용법: docs/model-v2-train.md

A 단계(Phase 3):  openai/whisper-small → Zeroth(A1) + KsponSpeech v2(A2), G2P 라벨, 기존 증강 전부.
B 단계 이후:       --init_model <A 의 best> 로 이어서, 소스와 비율(--mix)을 바꾼다. docs/model-v2-b-plan.md

라벨 (§3.1, CLAUDE.md "라벨 규약 v2")
  - label_type=g2p            → label = G2P(transcript) 를 다시 만든다(g2p_label_cache, T1 과 같은 규약).
  - human_asheard / synthetic_asheard / pseudo → label 을 그대로 쓴다. G2P 를 절대 적용하지 않는다.
  - label_type 이 없는 옛 매니페스트(Zeroth)는 --legacy_as_g2p 를 줄 때만 g2p 로 읽는다. 없으면 중단.
  - source=kspon 은 prepare_kspon_v2.py 로 `*` 발화를 뺀 매니페스트만 받는다(규칙 5).

절대 원칙 검사 (어기면 시작 전에 멈춘다)
  - 간섭 화자 풀(--interferer_jsonl, Zeroth test) 이 학습·검증 발화와 겹치면 중단.
  - MUSAN noise·RIR 이 없으면 중단(--allow_no_noise 로만 우회). 증강 순서는 augment.FarFieldAugmentor 그대로.
  - G2P 엔진이 g2pk 가 아니거나(--require_g2pk), T1 매니페스트의 G2P 지문과 다르면 중단.
  - GPU 가 2장 이상 보이면 중단(DataParallel 에서 손실 구성요소 기록이 깨진다). CUDA_VISIBLE_DEVICES=0.

산출물 (<output_dir>, 기본 ckpt_v2/A — gitignore)
  checkpoint-*/        학습 중간 저장 (CTC 헤드 포함, 이어 학습·best 선택용)
  best/                표준 Whisper 폴더 + ctc_head.safetensors + ctc_head.json + train_v2_meta.json
  train_v2_meta.json   인자·데이터 구성·G2P 지문·메모리·best 지표·커밋
"""

import argparse
import datetime
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

import finetune_whisper as fw          # import 시 cuDNN 비활성화가 학습과 똑같이 적용된다
import ctc_jamo as J
import v2_mix as M

ROOT = Path(__file__).resolve().parent
ASHEARD_TYPES = ("human_asheard", "synthetic_asheard", "pseudo")
LABEL_TYPES = ("g2p",) + ASHEARD_TYPES
GIB = float(2 ** 30)


# ────────────────────────────────────────────
# 1. 데이터
# ────────────────────────────────────────────
def parse_sources(spec):
    """"zeroth_dataset=1,data_v2/kspon=2" → [(경로, 배수)]. 경로가 폴더면 그 안의 train.jsonl."""
    out = []
    for item in [s.strip() for s in (spec or "").split(",") if s.strip()]:
        path, mult = item, 1
        if "=" in item:
            head, tail = item.rsplit("=", 1)
            if tail.strip().isdigit():
                path, mult = head.strip(), int(tail)
        p = Path(os.path.expanduser(path))
        if p.is_dir():
            p = p / "train.jsonl"
        if mult < 1:
            raise SystemExit(f"❌ 배수는 1 이상: {item}")
        out.append((p, mult))
    return out


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"❌ {path}:{ln} JSON 오류: {e}")
    return rows


def check_kspon_manifest(path):
    meta_p = Path(path).parent / "prep_meta.json"
    if not meta_p.exists():
        raise SystemExit(
            f"❌ {path} 에 source=kspon 발화가 있는데 {meta_p.name} 이 없다. 현행 kspon_dataset 은 `*`(불명확 발음) "
            f"발화를 기호만 지우고 남긴다(계획서 §3.1 규칙 5). prepare_kspon_v2.py 로 다시 만든다.")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if "*" not in meta.get("drop_markers", []):
        raise SystemExit(f"❌ {meta_p}: drop_markers 에 '*' 가 없다 (규칙 5)")
    return meta


def load_source(path, legacy_as_g2p, g2p_needed_cb):
    """매니페스트 → (레코드, 통계). 라벨은 label_type 으로 분기한다."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"❌ 매니페스트 없음: {path}")
    raw = read_jsonl(path)
    st = Counter()
    kept, g2p_rows = [], []
    kspon_meta = None
    for obj in raw:
        dur = float(obj.get("duration") or 0)
        if dur < fw.MIN_SEC:
            st["skip_short"] += 1
            continue
        if dur > fw.MAX_SEC:
            st["skip_long"] += 1
            continue
        if not obj.get("wav_path"):
            st["skip_nowav"] += 1
            continue
        lt = obj.get("label_type")
        if lt is None:
            if not legacy_as_g2p:
                raise SystemExit(f"❌ {path}: label_type 없는 레코드. 정상 발화 G2P 매니페스트(Zeroth 등)면 "
                                 f"--legacy_as_g2p 를 준다. 들린 대로 라벨이면 label_type 을 먼저 채운다.")
            lt = "g2p"
            st["legacy_as_g2p"] += 1
        if lt not in LABEL_TYPES:
            raise SystemExit(f"❌ {path}: 모르는 label_type {lt!r} (허용: {', '.join(LABEL_TYPES)})")
        if obj.get("source") == "kspon" and kspon_meta is None:
            kspon_meta = check_kspon_manifest(path)
        rec = {"wav_path": obj["wav_path"], "transcript": (obj.get("transcript") or "").strip(),
               "label": (obj.get("label") or "").strip(), "label_type": lt,
               "canonical": (obj.get("canonical") or "").strip(),
               "source": obj.get("source") or path.parent.name, "duration": dur}
        if lt == "g2p":
            if not rec["transcript"]:
                st["skip_notranscript"] += 1
                continue
            g2p_rows.append(rec)
        kept.append(rec)

    if g2p_rows:
        label_map = g2p_needed_cb([r["transcript"] for r in g2p_rows], path.parent)
        for r in g2p_rows:
            r["label"] = (label_map.get(r["transcript"]) or "").strip()

    out = []
    for r in kept:
        lab = " ".join(r["label"].split())
        if len(lab) < 2:
            st["skip_nolabel"] += 1
            continue
        r["label"] = lab
        out.append(r)
        st["label_type:" + r["label_type"]] += 1
    st["kept"] = len(out)
    return out, dict(st), kspon_meta


def ctc_stats(records):
    """CTC 타깃 통계 (증강 전 길이 기준). 정렬 불가 = 필요한 최소 프레임 > 실제 프레임."""
    infeasible, dropped_chars, max_rate, n_tok = 0, 0, 0.0, 0
    for r in records:
        ids, dropped = J.encode(r["label"])
        dropped_chars += dropped
        n_tok += len(ids)
        frames = J.encoder_frames(int(r["duration"] * J.SR))
        if J.min_frames(ids) > frames:
            infeasible += 1
        max_rate = max(max_rate, len(ids) / max(r["duration"], 1e-3))
    n = len(records)
    return {"n": n, "ctc_infeasible": infeasible, "ctc_infeasible_rate": infeasible / n if n else None,
            "ctc_tokens": n_tok, "non_hangul_chars_dropped": dropped_chars,
            "max_tokens_per_sec": round(max_rate, 1)}


def git_info():
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:                                   # noqa: BLE001
            return None
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "*.py"))}


# ────────────────────────────────────────────
# 2. Dataset · Collator
# ────────────────────────────────────────────
class V2Dataset(fw.WhisperPhoneticDataset):
    """기존 Dataset(증강·long-form·소음만 클립 그대로) + CTC 타깃과 실제 길이 프레임 수.
    long-form 은 같은 source 끼리만 잇는다(합성음과 실제 발화가 한 클립에 붙지 않게)."""

    def __init__(self, records, *a, **k):
        super().__init__(records, *a, **k)
        self._neighbors = M.SameSourceNeighbors(records)

    def _longform_candidates(self, idx):
        return self._neighbors.candidates(idx, 8)

    def __getitem__(self, idx):
        audio, label = self._sample(idx)
        feats = self.processor.feature_extractor(audio, sampling_rate=fw.TARGET_SR,
                                                 return_tensors="np").input_features[0]
        return {
            "input_features": feats,
            "labels": self.processor.tokenizer(label).input_ids,
            "ctc_targets": J.encode(label)[0],
            "ctc_input_length": J.encoder_frames(len(audio)),
        }


@dataclass
class V2Collator(fw.DataCollatorSpeechSeq2Seq):
    def __call__(self, features):
        batch = super().__call__(features)
        lens = [len(f["ctc_targets"]) for f in features]
        tg = torch.zeros(len(features), max(1, max(lens)), dtype=torch.long)
        for i, f in enumerate(features):
            if lens[i]:
                tg[i, :lens[i]] = torch.tensor(f["ctc_targets"], dtype=torch.long)
        batch["ctc_targets"] = tg
        batch["ctc_target_lengths"] = torch.tensor(lens, dtype=torch.long)
        batch["ctc_input_lengths"] = torch.tensor([f["ctc_input_length"] for f in features], dtype=torch.long)
        return batch


# ────────────────────────────────────────────
# 3. 모델 설정 (finetune_whisper.train() 과 같은 값)
# ────────────────────────────────────────────
def configure_model(model, processor, args):
    ids = processor.get_decoder_prompt_ids(language="ko", task="transcribe")
    model.config.forced_decoder_ids = ids
    model.config.suppress_tokens = []
    model.generation_config.language = "ko"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = ids
    # 앱(WhisperKit) 일치 디코딩: 반복 억제 없음
    model.generation_config.no_repeat_ngram_size = 0
    model.generation_config.repetition_penalty = 1.0
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = args.mask_time_prob
    model.config.mask_time_length = 10
    model.config.mask_feature_prob = args.mask_feature_prob
    model.config.mask_feature_length = 10
    model.set_ctc(args.ctc_weight, args.ctc_dropout)


def make_trainer_class():
    from torch.utils.data import SequentialSampler
    from transformers import Seq2SeqTrainer

    class HybridTrainer(Seq2SeqTrainer):
        """로그에 디코더 CE·CTC 손실을 따로 남기고(loss_ce/loss_ctc), 검증셋 여러 개를 한 번의 평가로 묶는다.

        v2_val      [(이름, V2Dataset)]. 지표는 eval_<이름>_*. 첫 번째 셋의 손실·CER 은 eval_loss_ce·eval_cer 로도 남는다.
        v2_select   {"cer_base", "cer_margin"} 이면 eval_select(v2_mix.select_score) 를 더한다.
        v2_in_order True 면 학습 데이터를 섞지 않는다(비율 샘플링은 순서가 이미 정해져 있다)."""

        v2_val, v2_select, v2_in_order = (), None, False
        _ctc_out = None

        def _get_train_sampler(self, *a, **k):
            if self.v2_in_order:
                return SequentialSampler(self.train_dataset)
            return super()._get_train_sampler(*a, **k)

        def log(self, logs, *a, **k):
            m = self.accelerator.unwrap_model(self.model)
            if "loss" in logs and "eval_loss" not in logs:
                logs.update(m.pop_loss_parts("train"))
            super().log(logs, *a, **k)

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **gen_kwargs):
            out = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs)
            m = self.accelerator.unwrap_model(model)
            if self._ctc_out is not None and m.ctc_weight > 0:
                inp = self._prepare_inputs(inputs)
                with torch.no_grad(), self.compute_loss_context_manager():
                    enc = m.model.encoder(inp["input_features"]).last_hidden_state
                    ids = m.ctc_logits(enc).argmax(-1).cpu()
                for row, n in zip(ids, inp["ctc_input_lengths"].tolist()):
                    self._ctc_out.append(J.collapse(row[:n].tolist()))
            return out

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval", **gen_kwargs):
            """검증셋마다 evaluation_loop 를 돌고 지표를 하나로 합쳐 한 번만 로그·콜백에 넘긴다.
            셋마다 콜백을 부르면 조기 종료가 best 지표 없는 부분 결과를 본다."""
            self._gen_kwargs = {"max_length": self.args.generation_max_length, "num_beams": 1, **gen_kwargs}
            self.gather_function = self.accelerator.gather
            m = self.accelerator.unwrap_model(self.model)
            tok = self.v2_tokenizer
            merged, t0 = {}, time.time()
            for k, (name, ds) in enumerate(self.v2_val):
                m.pop_loss_parts("eval")
                self._ctc_out = []
                pre = f"eval_{name}"
                res = self.evaluation_loop(self.get_eval_dataloader(ds), description=f"Evaluation {name}",
                                           prediction_loss_only=False, ignore_keys=ignore_keys, metric_key_prefix=pre)
                pred = res.predictions.copy()
                pred[pred < 0] = tok.pad_token_id
                texts = tok.batch_decode(pred, skip_special_tokens=True)
                vm = M.val_metrics(ds.records, texts, self._ctc_out if m.ctc_weight > 0 else None)
                self._ctc_out = None
                vm.update(m.pop_loss_parts("eval"))
                merged.update({f"{pre}_{kk}": v for kk, v in vm.items()})
                merged[f"{pre}_loss"] = res.metrics[f"{pre}_loss"]
                if k == 0:
                    merged["eval_loss"] = merged[f"{pre}_loss"]
                    merged["eval_cer"] = vm["cer_dec"]
                    merged.update({"eval_" + kk: vm[kk] for kk in ("loss_ce", "loss_ctc") if kk in vm})
                for r, t in list(zip(ds.records, texts))[:3]:
                    print(f"\n  📋 [{name}] 정답 {r['label'][:60]}\n       예측 {t[:60]}")
            if self.v2_select:
                merged["eval_select"] = M.select_score(
                    merged["eval_b2_preserved_dec"], merged["eval_zeroth_cer_dec"], **self.v2_select)
            merged["eval_runtime"] = round(time.time() - t0, 1)
            self.log(merged)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, merged)
            return merged

    return HybridTrainer


def resolve_cer_base(args):
    """best 선택의 깨끗한 발화 CER 기준. 인자가 없으면 이어받는 모델(A)의 기록에서 읽는다."""
    if args.select_cer_base is not None:
        return args.select_cer_base
    p = Path(args.init_model or "") / "train_v2_meta.json"
    if args.init_model and p.exists():
        v = (json.loads(p.read_text(encoding="utf-8")).get("best") or {}).get("zeroth_cer_dec")
        if v is not None:
            return float(v)
    raise SystemExit(f"❌ --best_metric eval_select 에는 A 의 Zeroth validation CER 이 필요하다. {p} 의 "
                     f"best.zeroth_cer_dec 가 없으면 --select_cer_base 로 준다")


def build_trainer(model, processor, args, train_ds, val_sets, eval_steps, use_cpu=False):
    from transformers import EarlyStoppingCallback, Seq2SeqTrainingArguments
    targs = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp16=args.precision == "fp16",
        bf16=args.precision == "bf16",
        gradient_checkpointing=args.grad_ckpt,
        predict_with_generate=True,
        generation_max_length=args.gen_max_length,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        logging_steps=args.logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model=args.best_metric,
        greater_is_better=False,
        save_total_limit=args.save_total_limit,
        report_to="none",
        dataloader_num_workers=args.num_workers,
        # False 필수: 기본(True)이면 Trainer 가 forward 인자에 없는 키(ctc_input_length)를 collator 앞에서 지운다
        remove_unused_columns=False,
        label_names=["labels"],
        seed=args.seed,
        use_cpu=use_cpu,
    )
    collator = V2Collator(processor=processor, decoder_start_token_id=model.config.decoder_start_token_id)
    trainer = make_trainer_class()(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=val_sets[0][1], data_collator=collator,
        processing_class=processor.feature_extractor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
    )
    trainer.v2_val = val_sets
    trainer.v2_tokenizer = processor.tokenizer
    trainer.v2_in_order = bool(args.mix)
    if args.best_metric == "eval_select":
        trainer.v2_select = {"cer_base": args.select_cer_base, "cer_margin": args.select_cer_margin}
    return trainer


# ────────────────────────────────────────────
# 4. 본체
# ────────────────────────────────────────────
def main():
    args = parse_args()
    t_start = time.time()
    out_dir = Path(args.output_dir)

    # ── 인자 조합 (오래 걸리는 단계 앞에서 멈춘다) ──
    try:
        mix = M.parse_mix(args.mix)
        sources = ([(g, parse_sources(p)[0][0], 1) for g, p in M.parse_group_sources(args.sources)] if mix
                   else [(None, p, m) for p, m in parse_sources(args.sources)])
    except ValueError as e:
        raise SystemExit(f"❌ {e}")
    if not sources:
        raise SystemExit("❌ --sources 가 비었다")
    if mix and args.max_steps <= 0:
        raise SystemExit("❌ --mix 에는 --max_steps 가 필요하다 (비율 샘플링에는 에폭이 없다)")
    if args.best_metric == "eval_select":
        if not args.val_b2_jsonl:
            raise SystemExit("❌ --best_metric eval_select 에는 --val_b2_jsonl 이 필요하다")
        args.select_cer_base = resolve_cer_base(args)
        print(f"🎯 best = B2 validation 디코더 보존율이 가장 높은 것, 단 Zeroth CER ≤ {args.select_cer_base:.4f} + {args.select_cer_margin}")

    # ── G2P 규약 ──
    from g2p_label_cache import _engine_name, build_label_map, g2p_signature
    engine, sig = _engine_name(), g2p_signature()
    if engine != "g2pk":
        msg = f"G2P 엔진이 g2pk 가 아니다({engine}) — T1 정답과 라벨 규약이 달라진다"
        if args.require_g2pk:
            raise SystemExit("❌ " + msg)
        print("⚠️ " + msg)
    t1_meta_p = Path(args.t1_meta)
    t1_sig = None
    if t1_meta_p.exists():
        t1_sig = json.loads(t1_meta_p.read_text(encoding="utf-8")).get("g2p_signature")
        if t1_sig and t1_sig != sig:
            msg = f"G2P 지문이 T1 과 다르다 (학습 {sig} / T1 {t1_sig}). 규약이 다른 라벨로 학습하면 T1 비교가 무의미하다"
            if not args.allow_g2p_mismatch:
                raise SystemExit("❌ " + msg + " (의도했으면 --allow_g2p_mismatch)")
            print("⚠️ " + msg)
    else:
        print(f"⚠️ {t1_meta_p} 없음 — T1 과의 G2P 지문 대조를 건너뜀")

    def g2p_cb(texts, cache_dir):
        return build_label_map(texts, cache_dir=cache_dir, desc=Path(cache_dir).name)

    # ── 데이터 ──
    print("\n📂 학습 소스")
    train, src_report, groups = [], [], {}
    for group, path, mult in sources:
        recs, st, kmeta = load_source(path, args.legacy_as_g2p, g2p_cb)
        hours = sum(r["duration"] for r in recs) / 3600
        src_report.append({"path": str(path), "group": group, "mult": mult, "hours": round(hours, 2), "stats": st,
                           "ctc": ctc_stats(recs), "kspon_prep": kmeta and {
                               k: kmeta.get(k) for k in ("drop_markers", "dropped", "n_written", "g2p_signature")}})
        if kmeta and kmeta.get("g2p_signature") not in (None, sig):
            print(f"  ⚠️ {path}: 전처리 때 G2P 지문({kmeta.get('g2p_signature')})이 지금({sig})과 다름 — "
                  f"label_type=g2p 라 지금 규약으로 다시 만든다")
        if mix:
            groups.setdefault(group, []).extend(recs)
        else:
            train.extend(recs * mult)
        print(f"  · {f'[{group}] ' if mix else ''}{path}: {len(recs):,}개 × {mult} ({hours:.1f}시간) {st}")
    mix_info = None
    if mix:
        sizes = {g: len(v) for g, v in groups.items()}
        try:
            sched = M.mix_schedule(sizes, mix, args.max_steps * args.batch_size * args.grad_accum, args.seed)
        except ValueError as e:
            raise SystemExit(f"❌ {e}")
        train = [groups[g][i] for g, i in sched]
        mix_info = {"spec": mix, "actual": M.mix_report(sched, sizes)}
        for g, v in mix_info["actual"].items():
            print(f"  ⚖️ {g}: {v['n']:,}개({v['share']:.1%}) — 풀 {v['pool']:,}개를 {v['passes']}바퀴")
    else:
        random.Random(args.seed).shuffle(train)
    if args.max_samples > 0:
        train = train[:args.max_samples]
    comp = Counter(r["source"] for r in train)
    print(f"  ✅ train {len(train):,}개 — 구성 " + ", ".join(f"{k} {v / len(train):.1%}" for k, v in comp.most_common()))

    val_path = Path(os.path.expanduser(args.val_jsonl))
    val, val_st, _ = load_source(val_path, args.legacy_as_g2p, g2p_cb)
    val = val[:args.max_val]
    print(f"  ✅ validation {len(val):,}개 ({val_path})")
    vals = [("zeroth", val)]
    if args.val_b2_jsonl:
        b2_path = Path(os.path.expanduser(args.val_b2_jsonl))
        b2, b2_st, _ = load_source(b2_path, False, g2p_cb)
        b2 = b2[:args.max_val]
        n_sites = M.val_metrics(b2, [r["label"] for r in b2]).get("n_sites", 0) if b2 else 0
        if not n_sites:
            raise SystemExit(f"❌ {b2_path}: 교란 자리가 0개다. canonical 이 있는 synthetic_asheard 매니페스트여야 한다")
        vals.append(("b2", b2))
        print(f"  ✅ B2 validation {len(b2):,}개, 교란 자리 {n_sites:,}개 ({b2_path})")

    pool_path = Path(os.path.expanduser(args.interferer_jsonl))
    pool = [o["wav_path"] for o in read_jsonl(pool_path) if o.get("wav_path")] if pool_path.exists() else []
    norm = lambda p: os.path.realpath(os.path.expanduser(p))          # noqa: E731
    train_wavs = {norm(p) for p in {r["wav_path"] for r in train}}
    val_wavs = {norm(r["wav_path"]) for _, v in vals for r in v}
    if train_wavs & val_wavs:
        raise SystemExit(f"❌ 학습과 검증에 같은 발화가 {len(train_wavs & val_wavs)}개 있다. 예: {next(iter(train_wavs & val_wavs))}")
    overlap = {norm(p) for p in pool} & (train_wavs | val_wavs)
    if overlap:
        raise SystemExit(f"❌ 간섭 화자 풀과 학습·검증 발화가 {len(overlap)}개 겹친다 (held-out 원칙). 예: {next(iter(overlap))}")
    print(f"  ✅ 간섭 화자 풀 {len(pool):,}개 ({pool_path}) — 학습·검증과 겹침 없음")

    ctc_all = ctc_stats(train)
    print(f"  🔤 CTC 타깃: 정렬 불가 {ctc_all['ctc_infeasible']}개({(ctc_all['ctc_infeasible_rate'] or 0):.3%}), "
          f"버린 비한글 {ctc_all['non_hangul_chars_dropped']:,}자, 최대 {ctc_all['max_tokens_per_sec']} 토큰/초 "
          f"(프레임 50/초)")

    # ── 증강 ──
    augmentor = None
    if not args.no_augment:
        from augment import FarFieldAugmentor
        augmentor = FarFieldAugmentor(
            noise_root=args.noise_root, rir_root=args.rir_root, snr_db_range=(5.0, 20.0),
            p_tail=args.p_tail, speech_files=pool if (args.competing_prob > 0 or args.babble_prob > 0) else [],
            p_competing=args.competing_prob, p_competing_own_rir=args.competing_own_rir_prob,
            p_hard_sir=args.competing_hard_prob, p_babble=args.babble_prob, p_hard_babble=args.babble_hard_prob,
        )
        aug_info = {"noise_files": len(augmentor.noise_files), "rir_files": len(augmentor.rir_files),
                    "speech_files": len(augmentor.speech_files)}
        print(f"  🎛️ 증강: {aug_info}")
        if (not augmentor.noise_files or not augmentor.rir_files) and not args.allow_no_noise:
            raise SystemExit(f"❌ MUSAN noise 또는 RIR 이 없다 ({args.noise_root} / {args.rir_root}). "
                             f"소음·잔향·소음만 클립 증강이 조용히 빠진다. 경로를 주거나 의식적으로 --allow_no_noise")
    else:
        aug_info = None
        print("⚠️ 증강 끔 (--no_augment)")

    # ── 공통 기록 ──
    meta = {
        "started": datetime.datetime.now().isoformat(timespec="seconds"), "command": " ".join(sys.argv),
        "args": vars(args), "git": git_info(), "g2p_engine": engine, "g2p_signature": sig,
        "t1_g2p_signature": t1_sig, "ctc_vocab_signature": J.vocab_signature(),
        "sources": src_report, "train_n": len(train), "train_composition": dict(comp), "mix": mix_info,
        "validation": {"path": str(val_path), "n": len(val), "stats": val_st},
        "validation_b2": {"path": str(b2_path), "n": len(b2), "stats": b2_st, "n_sites": n_sites}
        if args.val_b2_jsonl else None,
        "interferer_pool": {"path": str(pool_path), "n": len(pool)}, "ctc_train": ctc_all,
        "augmentor": aug_info,
    }

    if args.dry_run:
        print("\n🧪 DRY RUN — 라벨·CTC 타깃 표본")
        for r in train[:6]:
            toks, dropped = J.text_to_tokens(r["label"])
            print(f"  [{r['source']}/{r['label_type']}] {r['transcript'][:40]}")
            print(f"      label: {r['label'][:40]}")
            print(f"      ctc  : {' '.join(toks[:24])}{' …' if len(toks) > 24 else ''} (버림 {dropped})")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "dry_run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n  기록: {out_dir / 'dry_run_meta.json'}")
        return

    # ── GPU ──
    if not torch.cuda.is_available():
        raise SystemExit("❌ CUDA 없음")
    if torch.cuda.device_count() > 1:
        raise SystemExit(f"❌ GPU {torch.cuda.device_count()}장이 보인다. CUDA_VISIBLE_DEVICES=0 처럼 한 장만 준다")

    from transformers import WhisperProcessor, set_seed
    import whisper_ctc as W
    set_seed(args.seed)

    src = args.init_model or args.base_model
    processor = WhisperProcessor.from_pretrained(src, language="ko", task="transcribe")
    if args.init_model:
        model, head = W.load_hybrid(args.init_model)
        print(f"\n📥 이어서 학습: {args.init_model} (CTC 헤드: {'불러옴' if head else '없음 → 새로 초기화'})")
    else:
        model = W.WhisperCTC.from_pretrained(args.base_model)
        print(f"\n📥 새로 학습: {args.base_model} (CTC 헤드 새로 초기화)")
    configure_model(model, processor, args)
    n_params = sum(p.numel() for p in model.parameters())
    meta["model"] = {"source": src, "n_params": n_params, "ctc_head_params": sum(p.numel() for p in model.ctc_head.parameters())}
    print(f"  📊 파라미터 {n_params / 1e6:.1f}M (CTC 헤드 {meta['model']['ctc_head_params']:,}) · λ={args.ctc_weight}")

    train_ds = V2Dataset(train, processor, augmentor=augmentor, longform_prob=args.longform_prob,
                         longform_max_sec=args.longform_max_sec, noise_only_prob=args.noise_only_prob,
                         longform_window_sec=30.0)
    val_sets = [(name, V2Dataset(v, processor, augmentor=None)) for name, v in vals]

    eff = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, len(train) // eff)
    eval_steps = args.eval_steps or max(500, steps_per_epoch // 2)
    trainer = build_trainer(model, processor, args, train_ds, val_sets, eval_steps)

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "train_v2_meta.json"
    meta.update(steps_per_epoch=steps_per_epoch, eval_steps=eval_steps, effective_batch=eff)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n🚀 학습 시작 — train {len(train):,} / val {len(val):,} / 배치 {args.batch_size}×{args.grad_accum} "
          f"/ 스텝/에폭 {steps_per_epoch:,} / eval {eval_steps:,}스텝마다 / best={args.best_metric}")

    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    meta["memory"] = {"peak_alloc_gib": torch.cuda.max_memory_allocated() / GIB,
                      "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
                      "alloc_retries": torch.cuda.memory_stats().get("num_alloc_retries")}
    best_step = int(str(trainer.state.best_model_checkpoint or "-0").rsplit("-", 1)[-1])
    best_log = next((h for h in trainer.state.log_history if h.get("step") == best_step and "eval_loss" in h), {})
    if args.best_metric == "eval_select" and (trainer.state.best_metric or 0) > 1:
        print(f"⚠️ CER 제약을 지킨 체크포인트가 하나도 없다 (eval_select {trainer.state.best_metric:.4f}). best 는 규칙상 불합격이다")
    meta["best"] = {"metric": args.best_metric, "value": trainer.state.best_metric,
                    "zeroth_cer_dec": best_log.get("eval_zeroth_cer_dec"),       # 다음 단계의 CER 기준 (resolve_cer_base)
                    "metrics": {k: v for k, v in best_log.items() if k.startswith("eval_")},
                    "checkpoint": trainer.state.best_model_checkpoint, "global_step": trainer.state.global_step}
    meta["log_history"] = trainer.state.log_history
    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    meta["elapsed_h"] = round((time.time() - t_start) / 3600, 2)

    best_dir = out_dir / "best"
    W.export_hybrid(trainer.model, best_dir, processor,
                    extra={"stage": args.stage, "best_checkpoint": trainer.state.best_model_checkpoint,
                           "best_metric": args.best_metric, "best_value": trainer.state.best_metric})
    for p in (meta_path, best_dir / "train_v2_meta.json"):
        p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n💾 {best_dir} (표준 Whisper + {W.HEAD_WEIGHTS})")
    print(f"   best {args.best_metric}={trainer.state.best_metric} @ {trainer.state.best_model_checkpoint}")
    print(f"   메모리 최대 할당 {meta['memory']['peak_alloc_gib']:.2f} GiB / 예약 {meta['memory']['peak_reserved_gib']:.2f} GiB "
          f"/ 할당 재시도 {meta['memory']['alloc_retries']}")


def parse_args():
    ap = argparse.ArgumentParser(description="model-v2 학습 (whisper-small + CTC 자모 헤드)")
    ap.add_argument("--stage", default="A", help="기록용 단계 이름 (A/B/C′/C)")
    # 데이터
    ap.add_argument("--sources", default="zeroth_dataset=1,data_v2/kspon=1",
                    help="학습 매니페스트(폴더면 train.jsonl)=배수, 콤마 구분")
    ap.add_argument("--val_jsonl", default="zeroth_dataset/validation.jsonl")
    ap.add_argument("--mix", default="",
                    help='비율 샘플링. 예: "A=5,B2=2". 주면 --sources 는 그룹=경로("A=<zeroth>,A=data_v2/kspon,B2=<폴더>")이고 '
                         '--max_steps 가 필수다. 비우면 경로=배수 방식')
    ap.add_argument("--val_b2_jsonl", default="", help="B2 validation (synthetic_asheard, canonical 필수). 은폐·보존율을 잰다")
    ap.add_argument("--max_val", type=int, default=500, help="검증셋마다 상한")
    ap.add_argument("--interferer_jsonl", default="zeroth_dataset/test.jsonl",
                    help="경쟁 화자·babble 간섭 풀 = held-out Zeroth test (MUSAN speech 금지)")
    ap.add_argument("--legacy_as_g2p", action="store_true",
                    help="label_type 없는 레코드를 g2p 로 읽는다 (Zeroth 처럼 정상 발화 매니페스트일 때만)")
    ap.add_argument("--require_g2pk", action="store_true")
    ap.add_argument("--t1_meta", default="data_v2/testsets/T1.meta.json", help="G2P 지문 대조용")
    ap.add_argument("--allow_g2p_mismatch", action="store_true")
    ap.add_argument("--max_samples", type=int, default=0, help="섞은 뒤 train 상한 (0=전부, 배선 점검용)")
    # 모델
    ap.add_argument("--base_model", default="openai/whisper-small")
    ap.add_argument("--init_model", default=None, help="이어서 학습할 하이브리드(또는 Whisper) 체크포인트 폴더")
    ap.add_argument("--ctc_weight", type=float, default=float(os.environ.get("CTC_WEIGHT", "0.3")),
                    help="λ: 손실 = (1−λ)·CE + λ·CTC. 0 이면 현행 구조와 같다 (env CTC_WEIGHT)")
    ap.add_argument("--ctc_dropout", type=float, default=0.1)
    ap.add_argument("--mask_time_prob", type=float, default=0.05)
    ap.add_argument("--mask_feature_prob", type=float, default=0.05)
    # 학습
    ap.add_argument("--output_dir", default="ckpt_v2/A")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--num_epochs", type=float, default=5)
    ap.add_argument("--max_steps", type=int, default=0, help=">0 이면 에폭 대신 이 스텝에서 멈춤 (배선 점검)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--grad_ckpt", type=int, choices=(0, 1), default=1,
                    help="gradient checkpointing (서버 실측: 배치 8 은 끄면 OOM, docs/model-v2-env.md §5)")
    ap.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--eval_steps", type=int, default=0, help="0 이면 max(500, 에폭의 절반)")
    ap.add_argument("--logging_steps", type=int, default=50)
    ap.add_argument("--save_total_limit", type=int, default=2)
    ap.add_argument("--best_metric", default="eval_loss_ce",
                    help="best 선택 지표 (낮을수록 좋음). B 단계는 eval_select. 기본 디코더 CE — 앱 1단계는 디코더 출력만 쓰고, λ 가 달라도 비교된다")
    ap.add_argument("--select_cer_base", type=float, default=None,
                    help="eval_select 의 깨끗한 발화 CER 기준. 비우면 --init_model 의 train_v2_meta.json 에서 읽는다")
    ap.add_argument("--select_cer_margin", type=float, default=0.005)
    ap.add_argument("--gen_max_length", type=int, default=fw.MAX_LABEL_LEN, help="평가 생성 최대 토큰")
    ap.add_argument("--early_stopping_patience", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume_from_checkpoint", default=None)
    ap.add_argument("--dry_run", action="store_true", help="데이터·라벨·검사만 하고 끝 (GPU 불필요)")
    # 증강 (finetune_whisper.py 와 같은 이름·기본값은 run_server_pipeline.sh 의 값)
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--allow_no_noise", action="store_true")
    ap.add_argument("--noise_root", default=os.environ.get("MUSAN_NOISE_DIR", "/data/musan/noise"))
    ap.add_argument("--rir_root", default=os.environ.get("RIR_DIR", "/data/RIRS_NOISES/simulated_rirs"))
    ap.add_argument("--p_tail", type=float, default=0.3)
    ap.add_argument("--longform_prob", type=float, default=0.3)
    ap.add_argument("--longform_max_sec", type=float, default=28.0)
    ap.add_argument("--noise_only_prob", type=float, default=0.05)
    ap.add_argument("--competing_prob", type=float, default=float(os.environ.get("COMPETING_PROB", "0.3")))
    ap.add_argument("--competing_own_rir_prob", type=float, default=0.0)
    ap.add_argument("--competing_hard_prob", type=float, default=0.1)
    ap.add_argument("--babble_prob", type=float, default=float(os.environ.get("BABBLE_PROB", "0.3")))
    ap.add_argument("--babble_hard_prob", type=float, default=0.1)
    args = ap.parse_args()
    args.grad_ckpt = bool(args.grad_ckpt)
    return args


if __name__ == "__main__":
    main()

"""
whisper-small 전체 미세조정 메모리·속도 실측 (model-v2 Phase 0)
================================================================
목적: docs/model-v2-plan.md §5 의 배치·누적 시작값(추정)을 실측으로 바꾼다.
      배치 × 정밀도 × gradient checkpointing 조합마다 최대 VRAM 과 스텝당 시간을 잰다.

충실도:
  - 데이터 로딩(load_data, --apply_g2p), Dataset(long-form·noise-only), collator 는
    finetune_whisper.py 의 것을 그대로 import 해서 쓴다. 증강기(FarFieldAugmentor)도 같다.
  - 증강기 인자, 모델 설정(강제 디코더 토큰·SpecAugment), TrainingArguments 는
    finetune_whisper.train() 본문과 같은 값을 복제한다. train() 이 한 덩어리 함수라
    max_steps 만 바꿔 부를 수 없고, 이 단계에서는 학습 코드 본체를 고치지 않기 때문이다.
    → train() 의 해당 값이 바뀌면 이 파일의 build_augmentor / configure_model /
      make_training_args 도 같이 바꿔야 한다.
  - 증강 확률 기본값은 run_server_pipeline.sh 의 실제 호출값(경쟁 0.3, babble 0.3,
    꼬리 0.3, long-form 0.3, noise-only 0.05)이다.
  - cuDNN 은 finetune_whisper import 시점의 설정(현재 비활성)을 그대로 따른다.
    --_cudnn_probe 진단만 별도 프로세스 안에서 cuDNN 을 켜 보고 결과를 기록한다
    (학습 경로에는 영향 없음).

격리: 조합마다 새 프로세스에서 돈다. 앞 조합의 캐시·단편화가 다음 조합의 최대치에
      섞이지 않게 하기 위해서다. 메모리 부족(OOM)은 실패가 아니라 결과(status=oom)다.
      Windows 드라이버의 공유 메모리 넘침(sysmem fallback)은 OOM 대신 느려지므로,
      예약량이 물리 VRAM 을 넘으면 status=exceeds_vram 으로 기록하고 일찍 멈춘다.

실행 (서버):
    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python bench_train_memory.py \\
        --json_dir zeroth_dataset --apply_g2p
    # 출력: results_v2/env_bench/<시각>/{env.json, results.jsonl, summary.md, logs/}
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

GIB = float(2 ** 30)
ZEROTH_TRAIN_N = 21763          # Zeroth train(22,263) − validation 500 (prepare_zeroth.py)
ROOT = Path(__file__).resolve().parent


# ────────────────────────────────────────────
# finetune_whisper.train() 과 같은 값의 구성 함수
# ────────────────────────────────────────────
def build_augmentor(cfg, splits):
    """train() 의 FarFieldAugmentor 구성과 같은 인자. 간섭 풀은 held-out test 스플릿."""
    if not cfg["use_augment"]:
        return None
    from augment import FarFieldAugmentor
    competing_files = []
    if cfg["competing_prob"] > 0 or cfg["babble_prob"] > 0:
        competing_files = [r["wav_path"] for r in splits.get("test", []) if r.get("wav_path")]
    return FarFieldAugmentor(
        noise_root=os.environ.get("MUSAN_NOISE_DIR", "/data/musan/noise"),
        rir_root=os.environ.get("RIR_DIR", "/data/RIRS_NOISES/simulated_rirs"),
        snr_db_range=(5.0, 20.0),
        p_tail=cfg["p_tail"],
        speech_files=competing_files,
        p_competing=cfg["competing_prob"],
        p_competing_own_rir=cfg["competing_own_rir_prob"],
        p_hard_sir=cfg["competing_hard_prob"],
        p_babble=cfg["babble_prob"],
        p_hard_babble=cfg["babble_hard_prob"],
    )


def configure_model(model, processor):
    """train() 의 모델 설정과 같은 값 (강제 디코더 토큰, 앱 일치 디코딩, SpecAugment)."""
    ids = processor.get_decoder_prompt_ids(language="ko", task="transcribe")
    model.config.forced_decoder_ids = ids
    model.config.suppress_tokens = []
    model.generation_config.language = "ko"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = ids
    model.generation_config.no_repeat_ngram_size = 0
    model.generation_config.repetition_penalty = 1.0
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_time_length = 10
    model.config.mask_feature_prob = 0.05
    model.config.mask_feature_length = 10


def make_training_args(cfg, output_dir, max_label_len):
    """train() 의 Seq2SeqTrainingArguments 와 같은 값. 바뀌는 것은 측정용 항목뿐:
    max_steps, gradient_checkpointing, 정밀도, 평가·저장 끔(평가는 따로 1회 잰다)."""
    from transformers import Seq2SeqTrainingArguments
    return Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        max_steps=cfg["warmup_steps"] + cfg["measure_steps"],
        learning_rate=cfg["lr"],
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp16=cfg["precision"] == "fp16",
        bf16=cfg["precision"] == "bf16",
        gradient_checkpointing=cfg["grad_ckpt"],
        predict_with_generate=True,
        generation_max_length=max_label_len,
        eval_strategy="no",
        save_strategy="no",
        logging_strategy="no",
        report_to="none",
        dataloader_num_workers=cfg["num_workers"],
        seed=cfg["seed"],
        disable_tqdm=True,
    )


# ────────────────────────────────────────────
# 자식 프로세스: 조합 1개 측정
# ────────────────────────────────────────────
def _is_oom(exc):
    import torch
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc)
    return ("out of memory" in msg.lower()) or ("CUBLAS_STATUS_ALLOC_FAILED" in msg)


def _summarize_rows(rows, warmup, eff_batch):
    # Adam 상태가 잡히기 전 스텝(스케일러가 옵티마이저를 건너뜀)은 빠르므로 빼고 본다
    first_opt = next((r["step"] for r in rows if r.get("optimizer_state_allocated")), 0)
    meas = [r for r in rows if r["step"] > max(warmup, first_opt)]
    if not meas:
        return {}
    walls = sorted(r["wall_s"] for r in meas)
    comps = [r["compute_s"] for r in meas]
    waits = [max(0.0, r["wall_s"] - r["compute_s"]) for r in meas]
    wall_med = statistics.median(walls)
    p90 = walls[min(len(walls) - 1, int(round(0.9 * (len(walls) - 1))))]
    comp_med = statistics.median(comps)
    return {
        "measured_steps": len(meas),
        "step_wall_median_s": wall_med,
        "step_wall_p90_s": p90,
        "step_compute_median_s": comp_med,
        "data_wait_median_s": statistics.median(waits),
        "samples_per_s": eff_batch / wall_med if wall_med > 0 else None,
        "samples_per_s_compute_only": eff_batch / comp_med if comp_med > 0 else None,
    }


def run_child(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    out_path = Path(cfg["result_path"])
    res = {k: cfg[k] for k in ("name", "precision", "grad_ckpt", "batch_size", "grad_accum")}
    res.update(status="running", error=None, rows=[])

    def dump():
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    import torch
    sys.path.insert(0, str(ROOT))
    import finetune_whisper as fw        # import 시 cuDNN 설정이 학습과 똑같이 적용된다
    from transformers import (WhisperProcessor, WhisperForConditionalGeneration,
                              Seq2SeqTrainer, TrainerCallback)

    res["cudnn_enabled"] = bool(torch.backends.cudnn.enabled)
    dev = torch.cuda.current_device()
    total_vram = torch.cuda.get_device_properties(dev).total_memory
    torch.zeros(1, device="cuda")
    free0, _ = torch.cuda.mem_get_info()
    res["total_vram_gib"] = total_vram / GIB
    # CUDA 컨텍스트 등 PyTorch 할당기 밖의 사용량(다른 프로세스 포함) — nvidia-smi 값과의 차이.
    # 할당기가 실제로 쓸 수 있는 VRAM = 전체 − 이 값. 넘침 판정에 쓴다.
    ctx_overhead = total_vram - free0 - torch.cuda.memory_reserved()
    res["ctx_overhead_gib"] = ctx_overhead / GIB
    dump()

    processor = WhisperProcessor.from_pretrained(cfg["model"], language="ko", task="transcribe")
    splits = fw.load_data(cfg["json_dir"], cfg["max_samples"], cfg["apply_g2p"])
    augmentor = build_augmentor(cfg, splits)
    if augmentor is not None:
        res["augmentor"] = {
            "noise_files": len(augmentor.noise_files), "rir_files": len(augmentor.rir_files),
            "speech_files": len(augmentor.speech_files), "p_noise": augmentor.p_noise,
            "p_reverb": augmentor.p_reverb, "p_competing": augmentor.p_competing,
            "p_babble": augmentor.p_babble, "p_tail": augmentor.p_tail,
        }
    train_ds = fw.WhisperPhoneticDataset(
        splits["train"], processor, augmentor=augmentor,
        longform_prob=cfg["longform_prob"], longform_max_sec=cfg["longform_max_sec"],
        noise_only_prob=cfg["noise_only_prob"],
    )
    val_records = splits.get("validation", splits["train"][:500])[:500]
    n_eval = cfg["eval_batches"] * cfg["batch_size"]
    val_ds = fw.WhisperPhoneticDataset(val_records[:n_eval], processor, augmentor=None)
    res["n_train_records"] = len(splits["train"])

    model = WhisperForConditionalGeneration.from_pretrained(cfg["model"])
    configure_model(model, processor)
    res["n_params"] = sum(p.numel() for p in model.parameters())
    res["attn_impl"] = getattr(model.config, "_attn_implementation", None)

    collator = fw.DataCollatorSpeechSeq2Seq(
        processor=processor, decoder_start_token_id=model.config.decoder_start_token_id)

    warmup = cfg["warmup_steps"]
    eff_batch = cfg["batch_size"] * cfg["grad_accum"]

    class StepProbe(TrainerCallback):
        """스텝마다 계산 시간(동기화 포함)·벽시계 시간·메모리 최대치를 기록한다.
        on_step_begin~on_step_end 는 배치를 이미 받은 뒤의 순전파·역전파·옵티마이저 구간이고,
        직전 on_step_end 부터의 간격은 데이터 대기까지 포함한 실제 스텝 간격이다."""

        def __init__(self):
            self.t_begin = None
            self.t_prev = None
            self.spilled = False
            self.first_opt_step = None   # fp16 스케일러가 앞 스텝을 건너뛰면 Adam 상태가 늦게 잡힌다

        def on_train_begin(self, args, state, control, **kw):
            torch.cuda.synchronize()
            self.t_prev = time.perf_counter()

        def on_step_begin(self, args, state, control, **kw):
            torch.cuda.synchronize()
            self.t_begin = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            torch.cuda.synchronize()
            t = time.perf_counter()
            free, total = torch.cuda.mem_get_info()
            opt = kw.get("optimizer")
            opt = getattr(opt, "optimizer", opt)
            opt_ready = bool(opt is not None and len(getattr(opt, "state", {})) > 0)
            row = {
                "step": state.global_step,
                "compute_s": t - self.t_begin,
                "wall_s": t - self.t_prev,
                "peak_alloc_gib": torch.cuda.max_memory_allocated() / GIB,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
                "device_used_gib": (total - free) / GIB,
                "optimizer_state_allocated": opt_ready,
            }
            self.t_prev = t
            res["rows"].append(row)
            res["steps_done"] = state.global_step
            res["optimizer_state_allocated"] = opt_ready
            if opt_ready and self.first_opt_step is None:
                self.first_opt_step = state.global_step
                res["first_optimizer_step"] = state.global_step
            # 공유 메모리 넘침(Windows sysmem fallback): 메모리 수치는 유효하나, 넘친 블록이
            # 실제로 쓰이면 크게 느려지므로 시간은 믿지 않는다(쓰지 않는 캐시만 넘치면 시간은 그대로).
            # 최대치는 Adam 상태가 잡힌 *다음* 스텝(상태 위에 순전파·역전파)에 나오므로
            # 그 스텝까지는 보고 멈춘다. Linux 에는 넘침이 없고 OOM 으로 끝난다.
            if torch.cuda.max_memory_reserved() + ctx_overhead > total_vram:
                self.spilled = True
                if (self.first_opt_step is not None
                        and state.global_step >= max(cfg["spill_stop_steps"], self.first_opt_step + 1)):
                    control.should_training_stop = True
            dump()
            return control

    label_lens = []

    class BenchTrainer(Seq2SeqTrainer):
        def training_step(self, model, inputs, *a, **k):
            lab = inputs.get("labels")
            if lab is not None:
                label_lens.append(int(lab.shape[1]))
            return super().training_step(model, inputs, *a, **k)

    probe = StepProbe()
    tmp_out = tempfile.mkdtemp(prefix="bench_v2_")
    trainer = BenchTrainer(
        model=model,
        args=make_training_args(cfg, tmp_out, fw.MAX_LABEL_LEN),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[probe],
    )

    torch.cuda.reset_peak_memory_stats()
    try:
        trainer.train()
        res["status"] = "exceeds_vram" if probe.spilled else "ok"
    except Exception as e:  # noqa: BLE001 — 메모리 부족은 기록 대상
        res["status"] = "oom" if _is_oom(e) else "error"
        res["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:400]}"
    res["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / GIB
    res["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
    res["device_used_peak_gib"] = max((r["device_used_gib"] for r in res["rows"]), default=None)
    # 이 GPU 에서의 여유 = 전체 − (최대 예약 + 컨텍스트). 음수면 물리 VRAM 을 넘었다.
    res["vram_headroom_gib"] = (total_vram - ctx_overhead - torch.cuda.max_memory_reserved()) / GIB
    # 단편화로 cudaMalloc 이 실패해 캐시를 비우고 재시도한 횟수(Linux 에서 한도에 닿았다는 신호)
    res["alloc_retries"] = torch.cuda.memory_stats().get("num_alloc_retries")
    if label_lens:
        res["label_tokens_max"] = max(label_lens)
        res["label_tokens_median"] = statistics.median(label_lens)
    res.update(_summarize_rows(res["rows"], warmup, eff_batch))
    dump()

    # ── 평가 1회: 학습 중 eval 과 같은 경로(predict_with_generate, 배치=학습 배치) ──
    ev = {"status": "skipped"}
    if cfg["eval_batches"] > 0 and res["status"] == "ok":
        stamps = []

        class EvalProbe(TrainerCallback):
            def on_prediction_step(self, args, state, control, **kw):
                torch.cuda.synchronize()
                stamps.append(time.perf_counter())

        trainer.add_callback(EvalProbe())
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            trainer.evaluate()
            ev["status"] = "ok"
        except Exception as e:  # noqa: BLE001
            ev["status"] = "oom" if _is_oom(e) else "error"
            ev["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:400]}"
        ev["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / GIB
        ev["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
        if torch.cuda.max_memory_reserved() + ctx_overhead > total_vram:
            ev["status"] = "exceeds_vram"
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]   # 첫 배치(워커 기동 포함) 제외
        ev["n_batches"] = len(stamps)
        ev["sec_per_batch"] = statistics.median(gaps) if gaps else None
    elif res["status"] == "exceeds_vram":
        ev["status"] = "skipped (학습이 VRAM 초과)"
    res["eval"] = ev
    dump()


# ────────────────────────────────────────────
# 자식 프로세스: cuDNN 진단 (학습 경로와 무관, 이 프로세스 안에서만 켬)
# ────────────────────────────────────────────
def run_cudnn_probe(out_path):
    import torch
    info = {"torch": torch.__version__, "cuda": torch.version.cuda,
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
            "CUDA_HOME": os.environ.get("CUDA_HOME")}
    try:
        info["cudnn_available"] = bool(torch.backends.cudnn.is_available())
        info["cudnn_version_torch"] = torch.backends.cudnn.version()
    except Exception as e:  # noqa: BLE001
        info["cudnn_version_error"] = repr(e)[:400]

    def dump():
        Path(out_path).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    dump()
    # whisper-small 인코더 입력부와 같은 Conv1d 2개 (80→768, 768→768 stride 2), 30초 mel
    conv1 = torch.nn.Conv1d(80, 768, 3, padding=1).cuda()
    conv2 = torch.nn.Conv1d(768, 768, 3, stride=2, padding=1).cuda()
    x = torch.randn(8, 80, 3000, device="cuda")

    def step():
        with torch.autocast("cuda", dtype=torch.float16):
            y = torch.nn.functional.gelu(conv2(torch.nn.functional.gelu(conv1(x))))
        y.float().pow(2).mean().backward()

    for mode, flag in (("cudnn_on", True), ("cudnn_off", False)):
        torch.backends.cudnn.enabled = flag
        try:
            for _ in range(2):
                step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                step()
            torch.cuda.synchronize()
            info[mode] = {"ok": True, "ms_per_iter": (time.perf_counter() - t0) * 100.0}
        except Exception as e:  # noqa: BLE001
            info[mode] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}
        dump()
    # Linux: 실제로 로드된 libcudnn 경로 (pip 휠의 것인지, 시스템 CUDA 의 것인지)
    maps = Path("/proc/self/maps")
    if maps.exists():
        libs = set()
        for line in maps.read_text().splitlines():
            if "libcudnn" in line:
                libs.add(line.split()[-1])
        info["loaded_libcudnn"] = sorted(libs)
    dump()


# ────────────────────────────────────────────
# 부모 프로세스: 환경 기록 → 조합별 실행 → 요약
# ────────────────────────────────────────────
def _kill_tree(proc):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           capture_output=True)
        else:
            os.killpg(proc.pid, 9)
    except Exception:  # noqa: BLE001
        proc.kill()


def _run_sub(argv, log_path, timeout):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    kw = {} if os.name == "nt" else {"start_new_session": True}
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve())] + argv,
                                stdout=log, stderr=subprocess.STDOUT, env=env, cwd=os.getcwd(), **kw)
        try:
            return proc.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            proc.wait()
            return proc.returncode, True


def collect_env():
    import torch
    import transformers
    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "transformers": transformers.__version__,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "MUSAN_NOISE_DIR": os.environ.get("MUSAN_NOISE_DIR", "/data/musan/noise"),
        "RIR_DIR": os.environ.get("RIR_DIR", "/data/RIRS_NOISES/simulated_rirs"),
    }
    try:
        import accelerate
        env["accelerate"] = accelerate.__version__
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update(gpu=p.name, total_vram_gib=p.total_memory / GIB,
                   compute_capability=f"{p.major}.{p.minor}")
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        env["nvidia_smi"] = q.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return env


def _fmt(v, nd=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def write_summary(out_dir, env, results, args):
    lines = [
        "# whisper 전체 미세조정 메모리·속도 실측",
        "",
        f"- 모델: `{args.model}` / GPU: {env.get('gpu')} ({_fmt(env.get('total_vram_gib'))} GiB)",
        f"- torch {env.get('torch')} (CUDA {env.get('torch_cuda')}) / transformers {env.get('transformers')}"
        f" / Python {env.get('python')} / {env.get('platform')}",
        f"- 학습 경로 cuDNN: {results[0].get('cudnn_enabled') if results else '—'} "
        f"(finetune_whisper import 결과)",
        f"- 스텝: 워밍업 {args.warmup_steps} + 측정 {args.measure_steps}, 누적 {args.grad_accum}, "
        f"워커 {args.num_workers}, train {results[0].get('n_train_records') if results else '—'}개",
        "",
        "| 정밀도 | GC | 배치 | 상태 | 최대 할당 GiB | 최대 예약 GiB | 컨텍스트 GiB | 이 GPU 여유 GiB | "
        "스텝 s (중앙) | 계산만 s | 데이터 대기 s | 샘플/s | Zeroth 1에폭 분 | 평가 최대 할당 GiB | "
        "평가 s/배치 | 라벨 토큰 최대 | 할당 재시도 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        sps = r.get("samples_per_s")
        epoch_min = (ZEROTH_TRAIN_N / sps / 60.0) if (sps and r.get("status") == "ok") else None
        ev = r.get("eval", {}) or {}
        timing_ok = r.get("status") == "ok"
        lines.append("| " + " | ".join([
            r["precision"], "on" if r["grad_ckpt"] else "off", str(r["batch_size"]),
            r.get("status", "?"),
            _fmt(r.get("peak_alloc_gib")), _fmt(r.get("peak_reserved_gib")),
            _fmt(r.get("ctx_overhead_gib")), _fmt(r.get("vram_headroom_gib")),
            _fmt(r.get("step_wall_median_s") if timing_ok else None),
            _fmt(r.get("step_compute_median_s") if timing_ok else None),
            _fmt(r.get("data_wait_median_s") if timing_ok else None),
            _fmt(sps if timing_ok else None, 1), _fmt(epoch_min, 0),
            _fmt(ev.get("peak_alloc_gib")) if ev.get("status") == "ok" else ev.get("status", "—"),
            _fmt(ev.get("sec_per_batch")),
            _fmt(r.get("label_tokens_max")),
            _fmt(r.get("alloc_retries")),
        ]) + " |")
    errs = [r for r in results if r.get("error")]
    if errs:
        lines += ["", "오류·OOM 메시지:", ""]
        lines += [f"- {r['name']}: `{r['error']}`" for r in errs]
    probe = env.get("cudnn_probe")
    if probe:
        lines += ["", "cuDNN 진단(별도 프로세스):", "", "```json",
                  json.dumps(probe, ensure_ascii=False, indent=1), "```"]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="whisper 전체 미세조정 메모리·속도 실측 (model-v2 Phase 0)")
    ap.add_argument("--json_dir", default="zeroth_dataset")
    ap.add_argument("--apply_g2p", action="store_true")
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--batch_sizes", default="4,8,16")
    ap.add_argument("--grad_ckpt", default="off,on", help="off,on 중 측정할 값(콤마)")
    ap.add_argument("--precisions", default="fp16", help="fp16,bf16,fp32 중 측정할 값(콤마)")
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--warmup_steps", type=int, default=5, help="통계에서 뺄 앞 스텝(워커 기동·스케일러 보정)")
    ap.add_argument("--measure_steps", type=int, default=40,
                    help="측정 스텝. 할당 최대치는 긴 라벨(long-form) 배치가 들어올 때 늦게 오른다")
    ap.add_argument("--max_samples", type=int, default=1500, help="train 레코드 상한 (Zeroth 소량)")
    ap.add_argument("--num_workers", type=int, default=6, help="train() 과 같은 값이 기본")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_batches", type=int, default=3, help="평가 1회 배치 수(0=생략)")
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--p_tail", type=float, default=0.3)
    ap.add_argument("--longform_prob", type=float, default=0.3)
    ap.add_argument("--longform_max_sec", type=float, default=28.0)
    ap.add_argument("--noise_only_prob", type=float, default=0.05)
    ap.add_argument("--competing_prob", type=float, default=0.3)
    ap.add_argument("--competing_own_rir_prob", type=float, default=0.0)
    ap.add_argument("--competing_hard_prob", type=float, default=0.1)
    ap.add_argument("--babble_prob", type=float, default=0.3)
    ap.add_argument("--babble_hard_prob", type=float, default=0.1)
    ap.add_argument("--timeout_sec", type=int, default=1800, help="조합 1개 제한 시간")
    ap.add_argument("--spill_stop_steps", type=int, default=3,
                    help="VRAM 초과(공유 메모리 넘침) 시 이 스텝 뒤 중단")
    ap.add_argument("--skip_cudnn_probe", action="store_true")
    ap.add_argument("--out_dir", default=None, help="기본 results_v2/env_bench/<시각>")
    ap.add_argument("--_child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_cudnn_probe", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._child:
        return run_child(args._child)
    if args._cudnn_probe:
        return run_cudnn_probe(args._cudnn_probe)

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("❌ CUDA GPU 가 필요합니다 (torch.cuda.is_available() == False)")

    out_dir = Path(args.out_dir or (ROOT / "results_v2" / "env_bench" / time.strftime("%Y%m%d-%H%M%S")))
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(exist_ok=True)
    json_dir = str(Path(args.json_dir).resolve())

    env = collect_env()
    print(f"🖥️  {env.get('gpu')} {_fmt(env.get('total_vram_gib'))} GiB / torch {env['torch']} / "
          f"transformers {env['transformers']}")

    if not args.skip_cudnn_probe:
        probe_path = out_dir / "raw" / "cudnn_probe.json"
        rc, to = _run_sub(["--_cudnn_probe", str(probe_path)], out_dir / "logs" / "cudnn_probe.log", 300)
        probe = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.exists() else {}
        probe["returncode"] = rc
        probe["timed_out"] = to
        env["cudnn_probe"] = probe
        print(f"🔬 cuDNN 진단: on={probe.get('cudnn_on')} off={probe.get('cudnn_off')} rc={rc}")

    # 캐시 데우기: 모델 다운로드와 G2P 라벨 캐시를 부모에서 한 번만 (자식 제한 시간 보호)
    sys.path.insert(0, str(ROOT))
    import finetune_whisper as fw
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    WhisperProcessor.from_pretrained(args.model, language="ko", task="transcribe")
    WhisperForConditionalGeneration.from_pretrained(args.model)
    splits = fw.load_data(json_dir, args.max_samples, args.apply_g2p)
    n_train = len(splits.get("train", []))
    batches = [int(b) for b in args.batch_sizes.split(",") if b.strip()]
    need = (args.warmup_steps + args.measure_steps) * max(batches) * args.grad_accum
    if n_train < need:
        print(f"⚠️ train {n_train}개 < 필요 {need}개 — 에폭이 넘어가며 워커 재기동 시간이 섞일 수 있음")
    env["n_train_records"] = n_train
    (out_dir / "env.json").write_text(json.dumps(env, ensure_ascii=False, indent=1), encoding="utf-8")

    base = {k: getattr(args, k) for k in (
        "model", "apply_g2p", "grad_accum", "warmup_steps", "measure_steps", "max_samples",
        "num_workers", "lr", "seed", "eval_batches", "p_tail", "longform_prob", "longform_max_sec",
        "noise_only_prob", "competing_prob", "competing_own_rir_prob", "competing_hard_prob",
        "babble_prob", "babble_hard_prob", "spill_stop_steps")}
    base["json_dir"] = json_dir
    base["use_augment"] = not args.no_augment

    results = []
    combos = [(p, g, b)
              for p in [s.strip() for s in args.precisions.split(",") if s.strip()]
              for g in [s.strip() == "on" for s in args.grad_ckpt.split(",") if s.strip()]
              for b in batches]
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as fout:
        for i, (prec, gc, bs) in enumerate(combos, 1):
            name = f"{prec}_gc{'on' if gc else 'off'}_b{bs}"
            cfg = dict(base, name=name, precision=prec, grad_ckpt=gc, batch_size=bs,
                       result_path=str(out_dir / "raw" / f"{name}.json"))
            cfg_path = out_dir / "raw" / f"{name}.cfg.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            print(f"▶️  [{i}/{len(combos)}] {name} ...", flush=True)
            t0 = time.time()
            rc, timed_out = _run_sub(["--_child", str(cfg_path)], out_dir / "logs" / f"{name}.log",
                                     args.timeout_sec)
            rp = Path(cfg["result_path"])
            r = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {
                k: cfg[k] for k in ("name", "precision", "grad_ckpt", "batch_size", "grad_accum")}
            if timed_out:
                r["status"] = "timeout"
                r.update(_summarize_rows(r.get("rows", []), args.warmup_steps,
                                         bs * args.grad_accum))
            elif r.get("status") in (None, "running"):
                r["status"] = "crash"
                r["error"] = r.get("error") or f"자식 프로세스 종료 코드 {rc} (logs/{name}.log 참고)"
            r["returncode"] = rc
            r["elapsed_s"] = time.time() - t0
            fout.write(json.dumps({k: v for k, v in r.items() if k != "rows"}, ensure_ascii=False) + "\n")
            fout.flush()
            results.append(r)
            print(f"   → {r['status']}  할당 {_fmt(r.get('peak_alloc_gib'))} GiB / 예약 "
                  f"{_fmt(r.get('peak_reserved_gib'))} GiB / 스텝 {_fmt(r.get('step_wall_median_s'))} s"
                  f"  ({r['elapsed_s']:.0f}s)", flush=True)
            write_summary(out_dir, env, results, args)

    print(f"\n✅ 완료: {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()

# model-v2 학습 환경 실측 (Phase 0)

- 작성일: 2026-11-30
- 기준 문서: `docs/model-v2-plan.md` §4·§5·§7(Phase 0)
- 측정 스크립트: [bench_train_memory.py](../bench_train_memory.py)
- 원자료(커밋 안 함, 편집 PC 에만 있음): `results_v2/env_bench/20261130-rtx4060laptop/`

> **이 표는 RTX 3080 학습 서버에서 잰 값이 아니다.** 편집용 PC(RTX 4060 Laptop 8GB)에서 같은 코드
> 경로로 잰 대리 측정이다. 이 PC 는 학습에 쓰지 않기로 해서 측정에 쓴 환경(venv·모델·데이터)은
> 2026-11-30 에 삭제했다. **Phase 0 의 남은 일은 서버 실측(§7)이다.**
> - **메모리(최대 할당)** 는 같은 torch/transformers 버전이면 GPU 종류와 거의 무관하므로
>   10GB에 들어가는지 미리 판단하는 데 쓸 수 있다.
> - **속도** 는 GPU마다 다르다. 조합끼리의 상대 비교로만 쓰고, 절대값은 서버 실측으로 바꾼다.

---

## 1. 결론

1. **gradient checkpointing(GC)을 끄면 배치 4만 10GB에 들어간다.** 배치 4의 최대 할당은 7.02 GiB였다.
   배치 8은 Adam 상태가 잡히기도 전인 첫 스텝에서 이미 8.92 GiB를 넘겨 실패했다.
   Adam 상태(파라미터 2.42억 × 8바이트 = 1.80 GiB)를 더하면 10.7 GiB 이상이어서 3080에 안 들어간다.
2. **GC를 켜면 배치 4·8·16 모두 최대 할당이 4.5~6.1 GiB로 여유가 있다.**
   GC를 켜면 활성값이 작아져 최대치를 정하는 것은 가중치·기울기·Adam 상태(약 3.6 GiB)다.
3. **처리량은 조합끼리 차이가 작다(이 GPU 기준 초당 6.7~8.5샘플).** GC 끔 배치 4가 가장 빠르고
   GC 켬 배치 8은 그보다 8% 느리다.
4. **계획서 §5의 "배치 8 × 누적 2, fp16"은 GC 없이는 10GB에 들어가지 않는다.** 수정 제안은 §5.
5. **cuDNN 비활성화가 지금도 필요한지는 확인하지 못했다**(서버 문제라서). 다만 Whisper에서 cuDNN이
   맡는 부분은 작아서, 꺼 둔 채 가도 속도 손해가 거의 없다(§6).

---

## 2. 측정 환경

| 항목 | 이번 측정 (대리, 편집 PC) | 대상 학습 서버 |
|---|---|---|
| 접속·경로 | — | SSH, `~/mingly_workspace/Voice-Model-Test`, `conda activate mingly`, 학습은 tmux `whisper_train` |
| GPU | RTX 4060 Laptop, 8,188 MiB, 드라이버 576.88 | RTX 3080 10GB |
| 할당기가 쓸 수 있는 VRAM | 6.92 GiB (전체 8.00 − WDDM·컨텍스트 1.07) | 약 9.5 GiB로 추정 (10 GiB − Linux 컨텍스트 0.3~0.5, 미측정) |
| OS / Python | Windows 11 / 3.10.0 | Linux / 미확인 |
| torch / CUDA / cuDNN | 2.5.1+cu124 / 12.4 / 9.1.0 (pip 휠 내장) | 미확인 |
| transformers / accelerate | 4.46.3 (`requirements.txt` 고정값) / 1.1.1 | 미확인 (`requirements.txt` 는 4.46.3) |
| CPU | 16 논리 코어 | 미확인 |

**측정 조건** — `finetune_whisper.py` 의 실제 경로를 그대로 탔다.

- 데이터: Zeroth train 1,500개(샤드 1개에서 무작위), validation 100개, test 457개(경쟁 화자·babble 간섭 풀).
  `--apply_g2p` 사용. 이 PC에는 g2pk(MeCab)가 없어 폴백 G2P로 라벨을 만들었다. 이 차이는 라벨 길이에만 영향을 준다.
- 증강: 경쟁 화자 0.3, babble 0.3, 꼬리 0.3, long-form 0.3, noise-only 0.05 (`run_server_pipeline.sh` 의 값).
  MUSAN·RIR 코퍼스가 이 PC에 없어 소음·잔향·noise-only는 꺼진 채로 쟀다. 입력은 항상 30초 mel로 패딩되므로
  메모리에는 영향이 없고, CPU 부하는 서버보다 가볍다.
- 학습 설정: fp16, AdamW(Trainer 기본), LR 2e-5, SpecAugment 켬, 데이터 로더 워커 6, 누적 1.
  cuDNN은 `finetune_whisper` 를 import한 결과 그대로 꺼진 상태였다.
- 스텝: 워밍업 5 + 측정 20. 조합마다 새 프로세스에서 돌렸다.
  fp16 스케일러가 첫 1~2 스텝의 옵티마이저를 건너뛰므로 Adam 상태는 2~3번째 스텝에 잡히고,
  최대치는 그다음 스텝에 나온다. 통계에서는 그 전 스텝을 뺐다.

---

## 3. 실측 표 (RTX 4060 Laptop, whisper-small, fp16)

| GC | 배치 | 최대 할당 GiB | 최대 예약 GiB | 측정 스텝 | 스텝 s (중앙값) | 샘플/s | Zeroth 1에폭 (분) | 평가 최대 할당 GiB | 이 노트북에서의 결과 |
|---|---|---|---|---|---|---|---|---|---|
| 끔 | 4 | **7.02** | 7.31 | 20 | 0.471 | **8.5** | 43 | — | 예약량이 물리 VRAM을 0.38 GiB 넘음. 공유 메모리로 넘쳤으나 스텝 시간은 일정 |
| 끔 | 8 | **≥ 8.92** (첫 스텝 실패 시점, Adam 상태 전) | — | 0 | — | — | — | — | 첫 스텝에서 `CUDA error: unknown error` (공유 메모리 한도) |
| 끔 | 16 | **≥ 11.04** (OOM 시점) | — | 0 | — | — | — | — | 첫 스텝에서 OOM |
| 켬 | 4 | **4.52** | 5.05 | 20 | 0.595 | 6.7 | 54 | 3.58 (0.52 s/배치) | 정상 |
| 켬 | 8 | **4.55** | 6.99 | 17 | 1.019 | 7.8 | 46 | — | 22번째 스텝에 예약량이 한도를 넘어 중단(시간 영향 없음) |
| 켬 | 16 | **6.11** | 10.13 | 20 | 1.965 | 8.1 | 45 | — | 예약량이 단편화로 10.13 GiB까지 늘었으나 스텝 시간은 일정 |

- **데이터 대기 시간**은 모든 조합에서 0.00 s였다. 워커 6개로 데이터 로딩이 병목이 아니었다(MUSAN·RIR 제외 조건).
- **1에폭 시간**은 Zeroth train 21,763개 기준으로 이 GPU에서 잰 값이다. 3080 값은 다르다.
- GC 끔 배치 4와 GC 켬 배치 16은 기본 실행에서 측정 스텝이 2개뿐이어서, 넘침 중단을 끄고 25스텝 다시 돌린 값을 적었다.
  넘침 전후로 스텝 시간이 변하지 않아 공유 메모리로 넘어간 것은 쓰지 않는 캐시 블록으로 본다.
- 평가(`predict_with_generate`, 생성 최대 256 토큰) 최대 할당은 학습보다 낮다(배치 4: 3.58 GiB).
  배치 8·16 평가는 이 노트북에서 학습 단계가 VRAM을 넘어 건너뛰었다.

### 관찰

- **할당 최대치는 실행 중에 늦게 오른다.** GC 켬 배치 16은 4번째 스텝 5.55 GiB에서 17번째 스텝 6.11 GiB로
  올랐다. 긴 라벨(long-form 이어붙이기, 최대 190 토큰) 배치가 들어올 때다. 그래서 스크립트 기본 측정 스텝을 40으로 늘렸다.
- **예약량은 할당량보다 계속 커진다(단편화).** 라벨 길이가 배치마다 달라서다. GC 켬 배치 16은 할당 6.11 GiB인데
  예약은 10.13 GiB였다. Linux에서는 한도에 닿으면 PyTorch가 캐시를 비우고 다시 할당하므로 OOM은 아니지만 그때마다 시간이 든다.
  서버 실측 표의 "할당 재시도" 열이 0보다 크면 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (Linux 전용)를 비교해 본다.
- 계획서 §4가 인용한 "T4, 배치 4, fp16 최대 6.21GB"보다 이 저장소 경로(GC 끔, 배치 4)의 최대 할당이 높다(7.02 GiB = 7.54 GB).

---

## 4. RTX 3080 10GB에 들어가는가 (추정)

판정 기준: 최대 할당 + 단편화 여유 1.5~2 GiB ≤ 약 9.5 GiB.

| GC | 배치 | 최대 할당 GiB | 판정 | 비고 |
|---|---|---|---|---|
| 끔 | 4 | 7.02 | 들어간다 (여유 약 2.5 GiB) | 가장 빠르나 여유가 가장 작다 |
| 끔 | 8 | ≥ 10.7 (8.92 + Adam 1.80) | 안 들어간다 | |
| 끔 | 16 | ≥ 12.8 (11.04 + Adam 1.80) | 안 들어간다 | |
| 켬 | 4 | 4.52 | 들어간다 | |
| 켬 | 8 | 4.55 | 들어간다 (여유 약 5 GiB) | |
| 켬 | 16 | 6.11 | 들어간다 | 단편화 재시도 확인 필요 |

- CTC 자모 헤드(Phase 3)는 Linear 하나와 배치 × 1,500프레임 로짓이 늘어나는 정도라 인코더 활성값에 비해 작다(추정). Phase 3에서 다시 잰다.
- C 단계(안심존 V100 32GB)에서는 GC 끔 배치 16도 들어갈 것으로 본다(≥ 12.8 GiB, 추정).

---

## 5. 계획서 §5 수정 제안 (확인 후 반영)

**A 단계 "설정 시작값"**

- 현재: `LR 2e-5, 배치 8 × 누적 2, fp16, 기존 증강 전부`
- 제안: `LR 2e-5, 배치 8 × 누적 2, fp16, gradient checkpointing 켬, 기존 증강 전부` (유효 배치 16 유지)

이유: 배치 8은 GC 없이 10GB에 들어가지 않는다. GC를 켜면 최대 할당이 4.55 GiB라서 CTC 헤드와 긴 라벨이 더해져도 여유가 크다.
처리량은 GC 끔 배치 4 × 누적 4보다 이 GPU에서 8% 낮다.

**서버 실측 뒤 고를 대안** (유효 배치 16 공통):

| 순서 | 설정 | 최대 할당 | 이 GPU 처리량 | 고르는 조건 |
|---|---|---|---|---|
| 1 (기본) | 배치 8 × 누적 2, GC 켬 | 4.55 GiB | 7.8 샘플/s | — |
| 2 | 배치 16 × 누적 1, GC 켬 | 6.11 GiB | 8.1 샘플/s | 서버에서 처리량이 5% 이상 높고 할당 재시도가 0일 때 |
| 3 | 배치 4 × 누적 4, GC 끔 | 7.02 GiB | 8.5 샘플/s | 서버에서 처리량이 10% 이상 높을 때. 여유가 작아 긴 학습 중 OOM 위험을 감수해야 한다 |

- B·C′ 단계는 A와 같은 배치·누적·GC를 쓴다(LR만 다름). 계획서 §5 표에는 배치가 A에만 적혀 있으므로
  "배치·누적·GC는 A와 같다"를 공통 항목에 한 줄 더하는 것을 제안한다.
- 평가 배치는 `finetune_whisper.py` 가 학습 배치와 같게 둔다. 평가 최대 할당은 학습보다 낮아 따로 바꿀 필요가 없다.
- §4 근거 칸의 "T4에서 … 6.21GB"에 "이 저장소 경로 실측(GC 끔, 배치 4): 7.02 GiB, 배치 8은 10GB 초과"를 더하는 것을 제안한다.
- 학습 코드에는 아직 GC 인자가 없다(`finetune_whisper.py` 의 `Seq2SeqTrainingArguments` 에 `gradient_checkpointing` 없음).
  v2 학습 스크립트를 만들 때 CLI 인자로 노출해야 한다(하드코딩 금지 원칙).

---

## 6. cuDNN 비활성화 — 지금도 필요한가

`finetune_whisper.py` 상단의 `torch.backends.cudnn.enabled = False` 는 그대로 두었다.

**이력** (git log)

- 2026-03-30 ~ 04-02: 서버(RTX 3080)에서 `CUDNN_STATUS_NOT_INITIALIZED` 가 반복돼 cuDNN을 무조건 껐다
  (`6df3bb4`, `7041fa4`, `bc93f72`). `bc93f72` 의 주석은 "libcudnn.so는 있으나 PyTorch CUDA 컨텍스트에서 초기화 불가"였다.
- 2026-07-23: `prepare_loanword_tts.py` 의 melo TTS에서 같은 오류가 다시 나서 같은 우회를 넣었다(`21300be`). 이것이 마지막 확인 기록이다.

**이번 확인 결과**

- **서버에서는 확인하지 못했다.** 유효성은 미확인이다.
- 이 노트북(pip 휠 내장 cuDNN 9.1.0)에서는 cuDNN이 정상 동작했다.
- **꺼 둔 비용은 작다.** Whisper에서 cuDNN을 쓰는 것은 인코더 입력부 Conv1d 2개뿐이다(어텐션·FFN은 cuBLAS·SDPA).
  같은 Conv1d 2개의 순전파+역전파(배치 8, fp16, 30초 mel) 시간은 cuDNN 켬 14.9 ms, 끔 13.4 ms였다.
  배치 8 학습 스텝(약 1,000 ms)의 1.5% 미만이고, 끈 쪽이 오히려 조금 빨랐다(이 GPU 기준).
  따라서 서버에서 cuDNN을 다시 켜는 것은 서두를 일이 아니다.

**서버에서 확인하는 방법**

`bench_train_memory.py` 를 서버에서 돌리면 첫 단계로 별도 프로세스 안에서만 cuDNN을 켜 보고
결과를 `env.json` 과 `summary.md` 에 남긴다. 학습 경로의 cuDNN 설정은 바꾸지 않는다.

- `cudnn_on.ok` 가 `false` 이면 불일치가 여전히 있다는 뜻이다. 오류 메시지가 함께 남는다.
- `loaded_libcudnn` 에는 실제로 로드된 libcudnn 경로가 남는다. 이 경로가 pip 휠
  (`site-packages/nvidia/cudnn`)이 아니라 시스템 CUDA(`/usr/local/cuda…`)를 가리키면,
  `LD_LIBRARY_PATH` 가 다른 버전의 cuDNN을 먼저 잡는 것이 원인일 가능성이 있다(추정).
- 예전 커밋 메시지에는 "cuDNN 메모리 할당 버그"라는 표현도 있다. 그래서 `NOT_INITIALIZED` 가
  실제로는 VRAM 부족의 다른 증상이었을 가능성도 있다(추정). 이 진단은 VRAM이 빈 상태에서만 확인한다.

---

## 7. 서버 실측 절차

전제: `feat/model-v2` 브랜치가 원격(origin)에 push 돼 있어야 한다.
명령은 사용자가 SSH 로 서버에 접속해 실행한다.

### 7-1. 상태 확인 (이것만 먼저 실행하고 출력을 공유)

```bash
cd ~/mingly_workspace/Voice-Model-Test
conda activate mingly
nvidia-smi                                   # 다른 학습이 GPU 를 쓰고 있는지
tmux ls
git status -sb | head -5; git log -1 --oneline
ls augment.py g2p_label_cache.py run_server_pipeline.sh
python -c "import torch, transformers, accelerate; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), transformers.__version__, accelerate.__version__, torch.cuda.get_device_name(0))"
ls -d /data/musan/noise /data/RIRS_NOISES/simulated_rirs
wc -l zeroth_dataset/*.jsonl
df -h ~ | tail -1
```

- 2026-11-30 에 받은 서버 파일 목록에는 2026-04-07 에 리포에서 지운 파일(`finetune_lora_local.py`,
  `precompute_npy.py`, `test_final.py` 등)이 남아 있고, 그 뒤에 생긴 `augment.py`(06-05),
  `run_server_pipeline.sh`(07-13), `g2p_label_cache.py`(08-14)가 없다. 목록이 예전 것이 아니라면
  서버 폴더의 코드는 4월 초 상태다. `bench_train_memory.py` 는 현재의 `finetune_whisper.py`·`augment.py` 가 필요하다.
- transformers 는 4.46 이상이어야 한다(`finetune_whisper.py` 가 `eval_strategy`·`processing_class` 를 쓴다).

### 7-2. v2 코드를 옆 폴더로 받기

학습이 돌고 있는 폴더의 파일을 바꾸면 그 학습의 데이터 로더가 새 코드를 읽을 수 있다.
그래서 v2 는 `git worktree` 로 옆 폴더에 받는다.

```bash
cd ~/mingly_workspace/Voice-Model-Test
git fetch origin feat/model-v2
# LFS 가중치(현행 모델·CoreML)는 측정에 필요 없어 받지 않는다. 필요해지면 그 폴더에서 git lfs pull
GIT_LFS_SKIP_SMUDGE=1 git worktree add -b feat/model-v2 ../Voice-Model-Test-v2 origin/feat/model-v2
```

서버 폴더가 git 저장소가 아니거나 `git fetch` 가 실패하면 여기서 멈추고 출력을 공유한다.

### 7-3. 측정 (GPU 가 비어 있을 때만)

```bash
tmux new -s v2_bench
cd ~/mingly_workspace/Voice-Model-Test-v2
conda activate mingly
# MUSAN·RIR 이 /data 아래가 아니면 경로 지정: export MUSAN_NOISE_DIR=... RIR_DIR=...
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python bench_train_memory.py \
    --json_dir ~/mingly_workspace/Voice-Model-Test/zeroth_dataset --apply_g2p
# tmux 빠져나오기: Ctrl-b d  /  다시 보기: tmux attach -t v2_bench
cat results_v2/env_bench/*/summary.md
```

- 기본 조합은 배치 4/8/16 × fp16 × GC 끔/켬이고, 워밍업 5 + 측정 40 스텝이다. cuDNN 진단도 함께 돈다.
- 첫 실행은 whisper-small 다운로드(약 1GB)가 더해진다. 그 G2P 규약의 라벨 캐시가 없으면 Zeroth 전체의
  G2P 계산도 더해져 수십 분 걸릴 수 있다. 캐시는 `zeroth_dataset/.g2p_labels_*.json` 으로 남아 다음부터 재사용된다.
- "데이터 대기 s" 열이 0보다 크면 데이터 로더 워커 수가 병목이다(서버는 MUSAN·RIR 증강까지 포함).
- "할당 재시도" 열이 0보다 크면 단편화 완화 설정을 비교한다:

  ```bash
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 \
      python bench_train_memory.py --json_dir ~/mingly_workspace/Voice-Model-Test/zeroth_dataset \
      --apply_g2p --grad_ckpt on --skip_cudnn_probe --out_dir results_v2/env_bench/expseg
  ```

- `summary.md` 를 공유하면 이 문서 §3 아래에 "RTX 3080 (서버)" 표로 붙이고 §5 제안을 확정한다.

---

## 8. 확인하지 못한 것

- RTX 3080에서의 실측 전부. 메모리는 이번 값과 거의 같을 것으로 보지만, 속도와 컨텍스트 크기는 서버에서 재야 한다.
- 서버의 torch·transformers·cuDNN 버전과 cuDNN 불일치가 지금도 있는지.
- 서버 폴더의 코드 상태(받은 파일 목록으로는 4월 초 상태로 보임)와, 현재 `whisper_train` 세션이 학습 중인지.
- MUSAN·RIR을 포함했을 때 데이터 로딩이 병목인지.
- 긴 학습에서 단편화가 얼마나 쌓이는지(최대 25스텝만 관찰).
- 배치 8·16의 평가 단계 메모리(이 노트북에서는 학습 단계가 VRAM을 넘어 건너뜀).
- GC 끔 배치 8·16의 정확한 최대치(실패 시점의 하한값만 있음).
- bf16(3080이 지원)과 fp32 — 측정하지 않았다(`--precisions bf16,fp32` 로 잴 수 있음).
- g2pk 라벨과 폴백 G2P 라벨의 길이 차이가 메모리에 주는 영향(작다고 봄, 추정).
- CTC 헤드를 더한 뒤의 메모리(Phase 3), whisper-small의 기기별 지연·메모리(Phase 7).

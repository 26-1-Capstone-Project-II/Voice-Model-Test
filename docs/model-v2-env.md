# model-v2 학습 환경 실측 (Phase 0)

> **2026-12-29:** 학습 서버를 더 쓸 수 없다. 아래 서버 절차는 로컬 WSL2 에서 같은 경로로 실행한다(`docs/local-setup.md`).
> §3 의 RTX 4060 Laptop 실측이 이제 실제 학습 장비의 값이다.

- 작성일: 2026-11-30
- 기준 문서: `docs/model-v2-plan.md` §4·§5·§7(Phase 0)
- 측정 스크립트: [bench_train_memory.py](../bench_train_memory.py)
- 원자료(커밋 안 함): 서버 `~/mingly_workspace/Voice-Model-Test-v2/results_v2/env_bench/`,
  대리 측정분은 편집 PC `results_v2/env_bench/20261130-rtx4060laptop/`

> **판단 기준은 §1의 RTX 3080 서버 실측이다.** §3은 서버 실측 전에 편집용 PC(RTX 4060 Laptop 8GB)에서
> 잰 참고용 대리 측정이다. 그 PC 의 측정 환경은 삭제했고, 앞으로 학습·측정은 서버에서만 한다.

---

## 1. 결론 (RTX 3080 서버 실측 기준)

1. **GC를 끄면 배치 4만 들어간다.** 최대 할당 7.31 GiB, 여유 1.58 GiB. 배치 8·16은 OOM이다.
2. **GC를 켜면 배치 4·8·16 모두 돈다.** 최대 할당은 4.52 / 4.54 / 6.03 GiB다.
   배치 16은 예약 9.04 GiB로 여유가 0.48 GiB뿐이고 할당 재시도가 1회 있었다.
3. **권장: 배치 8 × 누적 2, fp16, GC 켬** (18.5 샘플/s, 최대 할당 4.55 GiB, 할당 재시도 0).
   소음·잔향 증강을 켜도 속도는 같고 데이터 대기는 0.00 s였다.
4. **cuDNN 불일치는 서버에 지금도 있다.** 비활성화를 유지한다(§6).
5. 계획서 §5 수정 제안은 §5. 계획서는 아직 고치지 않았다.

### RTX 3080 실측 표 (2026-11-30, whisper-small, fp16, 누적 1, 워밍업 5 + 측정 40, 워커 6, train 1,500)

환경: RTX 3080 (할당기 총량 9.77 GiB, 컨텍스트 0.26 GiB) / torch 2.5.1+cu121 / cuDNN 9.19 / 드라이버 535.183.01 /
transformers 4.46.3 / accelerate 1.13.0 / Python 3.10.20 / Linux 6.8.

| GC | 배치 | 상태 | 최대 할당 GiB | 최대 예약 GiB | 여유 GiB | 스텝 s | 데이터 대기 s | 샘플/s | Zeroth 1에폭 분 | 평가 최대 할당 GiB | 평가 s/배치 | 라벨 토큰 최대 | 할당 재시도 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 끔 | 4 | ok | 7.31 | 7.93 | 1.58 | 0.20 | 0.00 | 19.8 | 18 | 3.58 | 0.06 | 218 | 0 |
| 끔 | 8 | OOM | 9.44 (실패 시점) | 9.47 | 0.05 | — | — | — | — | — | — | 175 | 1 |
| 끔 | 16 | OOM | 9.38 (실패 시점) | 9.50 | 0.02 | — | — | — | — | — | — | 183 | 2 |
| 켬 | 4 | ok | 4.52 | 5.64 | 3.87 | 0.25 | 0.00 | 15.9 | 23 | 3.62 | 0.06 | 218 | 0 |
| 켬 | 8 | ok | 4.54 | 7.84 | 1.68 | 0.43 | 0.00 | 18.5 | 20 | 4.25 | 0.11 | 200 | 0 |
| 켬 | 16 | ok | 6.03 | 9.04 | 0.48 | 0.81 | 0.00 | 19.7 | 18 | 5.77 | 0.19 | 210 | 1 |

- **위 표는 MUSAN·RIR 이 꺼진 실행이다**(`noise=0 rir=0`, 코드 기본 경로 `/data/...` 가 없음).
  배치 8·GC 켬은 켠 상태로 다시 쟀다(`noise=930 rir=60000`):

  | 증강 | 최대 할당 GiB | 최대 예약 GiB | 여유(예약 기준) GiB | 스텝 s | 데이터 대기 s | 샘플/s | 할당 재시도 |
  |---|---|---|---|---|---|---|---|
  | 소음·잔향 끔 | 4.54 | 7.84 | 1.68 | 0.43 | 0.00 | 18.5 | 0 |
  | 소음·잔향 켬 | 4.55 | 8.83 | 0.69 | 0.43 | 0.00 | 18.5 | 0 |

  할당량·속도는 같고, **예약량은 실행마다 크게 달랐다**(원인 미확인, 배치별 라벨 길이에 따른 단편화로 추정).
  예약 기준 여유에는 PyTorch 가 비워 다시 쓸 수 있는 캐시가 포함돼 있지 않다. 할당 기준으로는 약 4.96 GiB가 남는다
  (9.77 − 0.26 − 4.55). 긴 학습에서는 "할당 재시도"와 OOM 을 확인한다.
- 서버의 코퍼스 후보: `/home/slim/mingly_workspace/data/`, `/hdd/aug_data/` (각각 `musan`, `RIRS_NOISES`).
  코드 기본값 `/data/...` 에는 없으므로 `MUSAN_NOISE_DIR`·`RIR_DIR` 을 지정해야 한다.
  두 곳의 파일 수는 같다(MUSAN noise 930, RIR 60,000. 내용 비교는 안 함). `/home/slim/...` 을 쓴다.
- `finetune_whisper.py` 는 코퍼스가 없어도 경고만 내고 학습한다. 학습 시작 로그의 `noise=`·`rir=` 를
  확인한다. v2 학습 코드에는 `run_vocab_pipeline.sh` 처럼 없으면 중단하는 검사를 넣는다.
- 서버의 GPU 는 **RTX 3080 2장**이다. 측정은 1장으로 했다. 2장 병행은 검토하지 않았다.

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

## 3. 참고: 대리 측정 표 (RTX 4060 Laptop, 서버 실측 전)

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

## 4. RTX 3080 10GB 적합 판정

§1의 서버 실측 표를 따른다. 대리 측정의 최대 할당과 비교하면 GC 켬은 거의 같았고(4.52 / 4.54 / 6.03 vs
4.52 / 4.55 / 6.11), GC 끔 배치 4는 서버에서 0.29 GiB 높았다(최대 라벨 218 vs 179 토큰. 원인은 추정).

- CTC 자모 헤드를 더한 메모리는 Phase 3에서 다시 잰다.
- C 단계(안심존 V100 32GB)의 설정은 거기서 따로 잰다.

---

## 5. 계획서 §5 수정 제안 (확인 후 반영)

**A 단계 "설정 시작값"**

- 현재: `LR 2e-5, 배치 8 × 누적 2, fp16, 기존 증강 전부`
- 제안: `LR 2e-5, 배치 8 × 누적 2, fp16, gradient checkpointing 켬, 기존 증강 전부` (유효 배치 16 유지)

이유(서버 실측): 배치 8은 GC 없이 OOM이다. GC를 켜면 최대 할당 4.55 GiB, 할당 재시도 0이다.
다만 예약 기준 여유는 실행에 따라 0.69~1.68 GiB였다(§1). 아래 표의 여유는 소음·잔향을 끈 실행의 값이다.

| 설정 (유효 배치 16) | 최대 할당 | 여유 | 샘플/s | 판단 |
|---|---|---|---|---|
| **배치 8 × 누적 2, GC 켬** | 4.54 GiB | 1.68 GiB | 18.5 | **채택 제안** |
| 배치 16 × 누적 1, GC 켬 | 6.03 GiB | 0.48 GiB | 19.7 | 6% 빠르지만 여유가 작고 재시도 1회. CTC 헤드를 더하면 더 빠듯해진다 |
| 배치 4 × 누적 4, GC 끔 | 7.31 GiB | 1.58 GiB | 19.8 | 7% 빠름. 할당이 커서 CTC 헤드·긴 라벨에 대한 안전 폭이 작다 |

처리량은 누적 1로 잰 값이다. 누적을 쓴 설정의 처리량은 따로 재지 않았다.

- B·C′ 단계는 A와 같은 배치·누적·GC를 쓴다(LR만 다름). 계획서 §5 표에는 배치가 A에만 적혀 있으므로
  "배치·누적·GC는 A와 같다"를 공통 항목에 한 줄 더하는 것을 제안한다.
- 평가 배치는 `finetune_whisper.py` 가 학습 배치와 같게 둔다. 평가 최대 할당은 학습보다 낮아 따로 바꿀 필요가 없다.
- §4 근거 칸의 "T4에서 … 6.21GB"에 "이 저장소 경로 RTX 3080 실측(GC 끔, 배치 4): 7.31 GiB, 배치 8은 OOM"를 더하는 것을 제안한다.
- 학습 코드에는 아직 GC 인자가 없다(`finetune_whisper.py` 의 `Seq2SeqTrainingArguments` 에 `gradient_checkpointing` 없음).
  v2 학습 스크립트를 만들 때 CLI 인자로 노출해야 한다(하드코딩 금지 원칙).

---

## 6. cuDNN 비활성화 — 지금도 필요한가

`finetune_whisper.py` 상단의 `torch.backends.cudnn.enabled = False` 는 그대로 두었다.

**이력** (git log)

- 2026-03-30 ~ 04-02: 서버(RTX 3080)에서 `CUDNN_STATUS_NOT_INITIALIZED` 가 반복돼 cuDNN을 무조건 껐다
  (`6df3bb4`, `7041fa4`, `bc93f72`). `bc93f72` 의 주석은 "libcudnn.so는 있으나 PyTorch CUDA 컨텍스트에서 초기화 불가"였다.
- 2026-07-23: `prepare_loanword_tts.py` 의 melo TTS에서 같은 오류가 다시 나서 같은 우회를 넣었다(`21300be`). 이것이 마지막 확인 기록이다.

**서버 확인 결과 (2026-11-30, RTX 3080)**

- cuDNN을 켜면 **`CUDNN_STATUS_NOT_INITIALIZED` 가 지금도 난다**(VRAM 이 빈 상태의 별도 프로세스). 끄면 정상이다(7.0 ms/반복).
  → **비활성화를 유지한다.**
- 로드된 libcudnn 은 conda 환경의 pip 휠(`site-packages/nvidia/cudnn`)이다. 따라서 "시스템 CUDA의 libcudnn이
  먼저 잡힌다"는 아래의 추정은 맞지 않는다. VRAM 부족 때문이라는 추정도 이번 결과로는 뒷받침되지 않는다.
- 원인은 미확인이다. cuDNN 9.19 휠과 드라이버 535의 호환 문제, 또는 `LD_LIBRARY_PATH` 의
  `/usr/local/cuda/lib64` 에 있는 다른 CUDA 라이브러리의 영향이 후보다(둘 다 추정). 학습에 쓰는 conda 환경은
  바꾸지 않는다.

**대리 측정 PC에서의 결과**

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

전제: `feat/model-v2` 브랜치가 **조직 저장소**(`26-1-Capstone-Project-II/Voice-Model-Test`)에 push 돼 있어야
한다. 서버의 `origin` 은 이 저장소다. 편집 PC 의 `origin` 은 개인 저장소이므로 조직 저장소를 별도 remote 로
추가해 push 한다. 명령은 사용자가 SSH 로 서버에 접속해 실행한다.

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

- 2026-11-30 확인: 서버 기존 폴더는 `main` 의 `cd4363e` 였다(`augment.py` 등은 있음).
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
# 서버에는 /data 아래에 코퍼스가 없다. 후보: /home/slim/mingly_workspace/data, /hdd/aug_data
export MUSAN_NOISE_DIR=~/mingly_workspace/data/musan/noise
export RIR_DIR=~/mingly_workspace/data/RIRS_NOISES/simulated_rirs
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

- 이전 학습(런 E)이 MUSAN·RIR 을 켠 상태였는지(Phase 1 기준선 해석에 필요).
- 예약량이 실행마다 달라지는 원인, `expandable_segments:True` 의 효과.
- 누적을 쓴 설정의 처리량.
- 긴 학습(수 시간)에서의 단편화와 OOM 여부.
- bf16·fp32.
- CTC 헤드를 더한 뒤의 메모리(Phase 3), whisper-small의 기기별 지연·메모리(Phase 7).
- cuDNN 초기화 실패의 원인.

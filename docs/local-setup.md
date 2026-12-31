# 로컬 학습 환경 (서버 종료 후)

- 작성일: 2026-12-29
- 상태: **§3, §4 를 모두 실행했고 A 재학습까지 마쳤다(2026-12-30).** 환경·데이터 결과는 §5, 학습·평가 결과는 `model-v2-train.md` §9.
- 배경: 학습 서버(RTX 3080)를 더 쓸 수 없다. A 체크포인트, T2 음성, `data_v2/` 는 회수하지 못했다.
  다른 문서의 "서버" 절차는 아래 WSL2 환경에서 같은 경로로 실행한다.

## 1. 장비와 역할

| PC | 역할 | 근거 |
|---|---|---|
| RTX 4060 Laptop 8GB, C: 여유 약 74GB(§3·§4-1 설치 뒤), RAM 31GB | 학습·평가·합성 | 배치 8 + GC 최대 할당 4.55 GiB 실측(`model-v2-env.md` §3). CTC 헤드를 더한 A 학습은 서버에서 5.48 GiB. 할당 한도 약 6.9 GiB |
| GTX 1660 Super 6GB, 여유 약 400GB | KsponSpeech 원본 보관·전처리(CPU) | 학습에는 쓰지 않는다. VRAM 이 빠듯하고, GTX 16 계열은 fp16 에서 NaN 사례가 알려져 있다(이 장비에서 확인하지 않음) |

### 시간 (추정)

60스텝 점검에서 스텝당 약 1.88초(약 8.5 샘플/s)였다(배치 8×2, fp16, GC 켬, CTC 헤드 포함, Zeroth 만, MUSAN 끔).
아래는 이 속도에 평가·저장 시간을 어림해 더한 값이다. MUSAN 을 켠 속도와 긴 학습의 발열은 재지 않았다.

| 런 | 스텝(유효 배치 16) | 시간 |
|---|---:|---:|
| A 재학습 / A-λ0 | 22,810 | 각 약 14.5시간 (A 실측. 검증 10회 약 2시간 포함) |
| B′ | 10,000 | 8.3시간 (실측. 검증 10회 약 3시간 포함) |

노트북이므로 전원을 연결하고 통풍을 확보한다. 발열로 느려지는 정도는 재지 않았다.
**본 학습 전에 절전을 끈다. 전원 버튼을 누르거나 덮개를 닫는 것도 대기 모드로 이어질 수 있다.** 평가 중 전원 버튼으로 대기 모드에 들어가
30분 동안 멈춘 적이 있다(2026-12-29). A 학습과 평가 중에는 사용자가 두 번 대기 모드로 두었다(2026-12-30, 68분과 약 20분). 두 번 모두 깨어난 뒤 오류 없이 이어졌다.
**이 PC 는 배터리로 바뀌면 몇 분 안에 절전한다**(배터리 화면·절전 시간 4분, 어댑터 연결 중에는 꺼져 있다).
B′ 학습 중 01:20 에 PC 가 예기치 않게 재부팅됐다(2026-12-31, 533스텝, 체크포인트 전). 블루스크린·하드웨어 오류 기록이 없어 원인은 모른다.
꺼지기 전 약 10분 동안 학습이 1.9 → 2.4초/스텝으로 느려졌다. 데이터·모델은 손상되지 않았고 처음부터 다시 돌렸다.

### 디스크 (4060)

| 항목 | GB |
|---|---:|
| 파이썬 환경 (추정) | 10 |
| Zeroth wav (실측. HF 캐시 약 5.4GB 는 wav 확인 뒤 지웠다) | 5.8 |
| KsponSpeech 가공본 (74시간, 16kHz, 추정) | 9 |
| MUSAN noise + RIR (실측) | 2.9 |
| 체크포인트 (런 하나에 보관 2~3개 × 약 3GB + best 1GB, 추정) | 10 |
| 합성 음성, 사전학습 모델 (추정) | 5 |

합계 약 43GB 다. 설치 뒤 WSL 사용량은 24GB 다. KsponSpeech 원본과 71469(약 194GB)는 4060 에 두지 않는다.
런이 끝나고 `best/` 를 확인한 뒤 `checkpoint-*` 를 지우면 런마다 5~10GB 가 돌아온다.
WSL2 가상 디스크는 파일을 지워도 저절로 줄지 않는다.

## 2. 백업 규칙

서버와 함께 A 체크포인트를 잃었다. 같은 일을 막기 위해 런이 끝날 때마다 두 번째 PC 로 복사한다.

- `ckpt_v2/<런>/best/` (약 1GB)
- `data_v2/testsets/`, `data_v2/synth_mispron/<T2·B2 런>/` (wav 포함. 다시 만들면 음성이 달라진다)
- `results_v2/eval/`

자체 합성음과 모델 가중치는 AI Hub 데이터가 아니다. `data_v2/kspon` 은 사용자의 학습 PC 두 대 사이에서만 옮긴다.

## 3. 설치 (4060, WSL2 Ubuntu)

경로를 서버와 같게 두면 기존 문서의 명령을 그대로 쓸 수 있다. 저장소와 데이터는 `/mnt/c` 가 아니라 WSL 홈에 둔다
(`/mnt/c` 는 작은 파일 읽기가 느리다).

```bash
# 0) 확인 (출력을 공유)
nvidia-smi; df -h ~; free -h; which conda; python3 --version

# 1) 저장소. 편집은 Windows 폴더에서, 실행은 여기서 한다. 커밋 뒤 여기서 git pull
mkdir -p ~/mingly_workspace && cd ~/mingly_workspace
GIT_LFS_SKIP_SMUDGE=1 git clone -b feat/model-v2 /mnt/c/Users/user/Voice-Model-Test Voice-Model-Test-v2
# 현행 모델(기준선용)은 Windows 폴더에서 복사한다
mkdir -p Voice-Model-Test/best_model_vocab_e
cp -r /mnt/c/Users/user/Voice-Model-Test/best_model_vocab_e/best Voice-Model-Test/best_model_vocab_e/

# 2) 환경 (conda 가 없으면 miniconda 를 먼저 설치)
conda create -n mingly python=3.10 -y && conda activate mingly
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
cd ~/mingly_workspace/Voice-Model-Test-v2 && pip install -r requirements.txt accelerate==1.13.0
python -c "import torch, transformers, g2pk; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"

# 3) 단위 테스트
for t in test_ctc_jamo test_v2_metrics test_mispron_synth test_competing_speaker test_babble test_whisper_ctc test_train_v2; do
  python $t.py > /tmp/$t.log 2>&1 && echo "ok   $t" || echo "FAIL $t (/tmp/$t.log)"; done
```

- **torch 는 2.5.1 로 고정한다.** torch 2.6 이상에서는 transformers 4.46.3 의 `--resume_from_checkpoint` 가
  `Weights only load failed` 로 멈춘다(2026-12-29 확인). 긴 학습이 끊겼을 때 이어 갈 수 없다.
- google-cloud-texttospeech 는 `mingly` 에 설치했다(기존 패키지 변경 0). melo 는 버전이 충돌해 복제 환경 `mingly-melo` 에 설치했다(`model-v2-synth.md` §9-6).

## 4. 데이터

### 4-1. Zeroth, 소음, 잔향 (4060)

```bash
cd ~/mingly_workspace/Voice-Model-Test-v2 && conda activate mingly
python prepare_zeroth.py          # → ~/mingly_workspace/Voice-Model-Test/zeroth_dataset
wc -l ~/mingly_workspace/Voice-Model-Test/zeroth_dataset/*.jsonl     # 기대: train 21,763 / validation 500 / test 457

mkdir -p ~/mingly_workspace/data && cd ~/mingly_workspace/data
# noise 만 푼다. MUSAN speech 는 쓰지 않으므로 디스크에 남기지 않는다
wget -O - https://www.openslr.org/resources/17/musan.tar.gz | tar xz musan/noise
wget https://www.openslr.org/resources/28/rirs_noises.zip && unzip -q rirs_noises.zip 'RIRS_NOISES/simulated_rirs/*' && rm rirs_noises.zip
find musan/noise -name '*.wav' | wc -l; find RIRS_NOISES/simulated_rirs -name '*.wav' | wc -l     # 기대: 930 / 60000
```

Zeroth 분할은 시드 42 로 고정돼 있다. 배포본이 그대로면 train·validation·test 와 T1 이 서버 때와 같다.
현행 모델의 T1 CER 이 0.037 로 다시 나오는지로 확인한다.

### 4-2. KsponSpeech (1660 PC 에서 받고 가공)

1. AI Hub "한국어 음성"(dataSetSn=123)을 사용자 계정으로 받는다. **받기 전에 페이지에서 압축 크기를 확인한다**(압축과 푼 파일이 함께 들어갈 자리가 필요하다).
2. 그 PC 의 WSL2 에 저장소와 환경을 §3 처럼 만들고(GPU 불필요) 가공한다.

```bash
PYTHONNOUSERSITE=1 python prepare_kspon_v2.py --require_g2pk \
    --audio_root <.pcm 루트> --trn <train.trn> --output_dir data_v2/kspon
cat data_v2/kspon/prep_meta.json
```

3. `data_v2/kspon` 폴더(약 9GB)를 외장 디스크나 로컬 네트워크로 4060 의 같은 경로에 옮긴다. **클라우드 저장소를 거치지 않는다.**
   매니페스트의 wav 경로는 절대 경로다. 두 PC 의 WSL 홈 경로가 다르면 고친다.

```bash
sed -i "s#\"wav_path\": \"[^\"]*/wavs/#\"wav_path\": \"$PWD/data_v2/kspon/wavs/#" data_v2/kspon/train.jsonl
python -c "import json,os; r=[json.loads(l) for l in open('data_v2/kspon/train.jsonl')]; print(len(r), sum(not os.path.exists(x['wav_path']) for x in r))"   # 뒤 숫자는 0
```

**서버 때와 다른 발화가 뽑힐 수 있다.** 이 스크립트는 "오디오가 있는 발화"에서 고르므로 푼 범위에 따라 결과가 달라진다
(`model-v2-train.md` §8-1). 새 A 는 옛 A 와 데이터가 조금 다른 모델로 본다.

## 5. 실행 결과 (2026-12-29, 4060)

코드 `e9fd326`, torch 2.5.1+cu121, transformers 4.46.3.

| 확인 | 결과 |
|---|---|
| 단위 테스트 | 모두 통과 |
| Zeroth | train 21,763 / validation 500 / test 457 |
| MUSAN noise / RIR | 930 / 60,000 |
| T1 매니페스트 | 457개, 제외 없음 |
| current T1 clean | CER 0.037, JER-L2 0.025 |
| current T5 JER-L1, noise 10 / 5 / 0 dB | 0.047 / 0.096 / 0.154 |
| current T5 JER-L1, babble 10 / 5 / 0 dB | 0.064 / 0.188 / 0.796 |
| current noise-only 50클립 | 환각률 40.0%, avgLogProb −1.539, 마진 0.739, 앱 노출 2.0% |
| 학습 점검 60스텝 (Zeroth 만, MUSAN 끔) | 최대 할당 5.42 GiB, 예약 7.39 GiB, 할당 재시도 0, 약 1.88초/스텝 |

current 의 수치는 모두 서버 기록(`model-v2-eval.md` §8)과 표시 자릿수까지 같다. 따라서 T1·T5 는 옛 A 의 수치와 직접 비교할 수 있다.
T2 는 음성을 다시 만들므로 옛 수치와 비교하지 않는다.

평가는 조건 하나(457발화)에 약 2분 걸린다. 예약 메모리가 8GB 에 가까우므로 학습 중에는 GPU 를 쓰는 다른 프로그램을 켜지 않는다.
### 5-1. KsponSpeech 와 배선 점검 (2026-12-30, 코드 `0b01b26`)

| 확인 | 결과 |
|---|---|
| 원본 (1660 PC, `C:\KsponSpeech`) | 압축 77GB, 푼 크기 약 112GB. 파일 개수·크기가 압축과 모두 일치. `train.trn` 620,000개의 음성 누락 0 |
| 1660 PC 환경 | 파이썬 패키지 99개 버전과 G2P 지문이 4060 과 같음. T1 457문장의 G2P 라벨도 같음 |
| 가공 | 60,000 중 train 몫 57,600 → **51,223개, 74.03시간**, 8.1GB, 42분 |
| 제외 | `*` 4,807, `u/` 만 738, `*`+`u/` 172, 전사 불량 360, 길이 300 |
| 전송 (LAN) | 파일 51,226개 해시 일치, 없는 wav 0. 두 PC 의 WSL 홈 경로가 같아 경로 수정 불필요 |
| 드라이 런 | train 72,986개, CTC 정렬 불가 1개, noise 930·RIR 60,000 |
| 배선 점검 60스텝 (MUSAN·RIR 켬) | 최대 할당 5.43 GiB, 예약 6.50 GiB, 할당 재시도 0, 약 1.83초/스텝, NaN 0 |

WSL 가상 디스크는 A 학습 중에 52GB 까지 커졌다. 다음 런 전에 C: 여유를 확인한다.

# 로컬 학습 환경 (서버 종료 후)

- 작성일: 2026-12-29
- 상태: **절차 초안. 아직 실행하지 않았다.** 시간·용량 가운데 "추정"은 실행 후 실측값으로 바꾼다.
- 배경: 학습 서버(RTX 3080)를 더 쓸 수 없다. A 체크포인트, T2 음성, `data_v2/` 는 회수하지 못했다.
  다른 문서의 "서버" 절차는 아래 WSL2 환경에서 같은 경로로 실행한다.

## 1. 장비와 역할

| PC | 역할 | 근거 |
|---|---|---|
| RTX 4060 Laptop 8GB, C: 여유 약 108GB, RAM 31GB | 학습·평가·합성 | 배치 8 + GC 최대 할당 4.55 GiB 실측(`model-v2-env.md` §3). CTC 헤드를 더한 A 학습은 서버에서 5.48 GiB. 할당 한도 약 6.9 GiB |
| GTX 1660 Super 6GB, 여유 약 400GB | KsponSpeech 원본 보관·전처리(CPU) | 학습에는 쓰지 않는다. VRAM 이 빠듯하고, GTX 16 계열은 fp16 에서 NaN 사례가 알려져 있다(이 장비에서 확인하지 않음) |

### 시간 (추정)

이 노트북의 실측은 7.8 샘플/s 다(배치 8, GC 켬, 소음·잔향 끔, CTC 헤드 없음). 서버는 벤치 18.5 → 실제 학습 14.6 샘플/s 로
느려졌다. 같은 비율이면 여기서는 약 6.2 샘플/s 다. 아래 범위의 양 끝이 이 두 값이다.

| 런 | 스텝(유효 배치 16) | 시간 |
|---|---:|---:|
| A 재학습 / A-λ0 | 22,860 | 각 13~16시간 |
| B′ | 10,000 | 6~7시간 |

노트북이므로 전원을 연결하고, 절전을 끄고, 통풍을 확보한다. 발열로 느려지는 정도는 재지 않았다.

### 디스크 (4060, 추정)

| 항목 | GB |
|---|---:|
| 파이썬 환경 (이전 실측) | 10 |
| Zeroth (HF 캐시 + wav) | 10~15 |
| KsponSpeech 가공본 (74시간, 16kHz) | 9 |
| MUSAN noise + RIR | 5 |
| 체크포인트 (런 하나에 보관 2~3개 × 약 3GB + best 1GB) | 10 |
| 합성 음성, 사전학습 모델 | 5 |

합계 약 50~55GB 다. KsponSpeech 원본과 71469(약 194GB)는 4060 에 두지 않는다.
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
- melo, google-cloud-texttospeech 는 합성 단계에서 설치한다(`model-v2-synth.md` §7). requirements 의 버전과 충돌하면 별도 환경을 만든다.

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

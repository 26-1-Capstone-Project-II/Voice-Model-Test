# Voice-Model-Test — Claude 작업 지침

이 리포는 Whisper 한국어 **발음 전사** 모델의 학습/증강/CoreML 변환(Python) 쪽이다.
(iOS 앱 On-Voice 는 별도 리포. 화자 게이트 등 앱 측 코드는 여기에 없다.)

## 작업 환경 — 로컬 PC 에서 학습 (2026-12-29 서버 종료)

학습 서버(RTX 3080)를 더 쓸 수 없다. 서버의 체크포인트·데이터는 회수하지 못했다. 전체 절차: `docs/local-setup.md`.

- **이 PC(RTX 4060 Laptop 8GB, 여유 약 100GB)** 에서 학습·평가·합성을 한다. 편집은 Windows 폴더, 실행은 WSL2 Ubuntu 의
  `~/mingly_workspace/Voice-Model-Test-v2`(`conda activate mingly`)에서 한다. 다른 문서의 "(서버)" 명령은 여기서 같은 경로로 실행한다.
- **다른 PC(GTX 1660 Super, 여유 약 400GB)** 는 AI Hub 원본 보관·전처리·백업용이다. 학습에 쓰지 않는다.
- 디스크가 제약이다. 큰 다운로드·설치 전에 크기와 남는 용량을 먼저 알린다. AI Hub 원본은 이 PC 에 두지 않는다.
- GPU 는 한 장이다. 학습과 합성·평가를 동시에 돌리지 않는다. 시작 전에 `nvidia-smi` 를 확인한다.
- 런이 끝나면 `best/`, 시험셋(음성 포함), 평가 결과를 다른 PC 에 복사한다.
- torch 는 2.5.1 로 고정한다(2.6 이상은 transformers 4.46.3 의 이어 학습이 깨진다).

## 경쟁 화자 증강(Competing-Speaker Augmentation) 워크스트림

목적: 다화자·소음 환경에서 모델이 전경(타깃) 화자에 집중하도록 학습.
On-Voice 앱의 화자 게이트(프론트엔드 방어)에 상보적인 **학습 측 방어 계층**이다.
마스터 플랜: On-Voice 리포 `docs/speaker-isolation-plan.md` §7 (Phase 3).
이 리포의 Phase 0 확인 결과·설계 결정: `docs/phase0-findings.md`.

### 절대 원칙 (위반 금지 — 충돌 시 구현 중단·질문)

- **라벨 무결성:** 라벨은 **타깃 화자 전사만**. 간섭 화자의 전사는 어떤 형태로도
  라벨·프롬프트에 끼면 안 된다. 증강기는 오디오만 입출력한다.
- **간섭원은 held-out 화자.** MUSAN speech 금지(라벨 부재·도메인 불일치).
  간섭 화자 집합은 학습 타깃 집합과 **화자 단위로 배타적**이어야 한다.
  → 데이터 소스 `Bingsu/zeroth-korean` 에 화자 ID 가 없으므로,
  **Zeroth 공식 test 스플릿**(OpenSLR-40 train/test 는 화자 배타적)을 간섭 풀로 사용한다.
  (`finetune_whisper.py` 가 `splits["test"]` wav 를 `FarFieldAugmentor(speech_files=...)` 로 전달)
- **증강 순서 고정:** 경쟁 화자 믹스 → RIR → MUSAN → SpecAugment.
  신규 스테이지는 `FarFieldAugmentor.__call__` **맨 앞단**. SpecAugment 는 파형이 아니라
  모델 내장(`model.config.apply_spec_augment=True`, mel 단계).
- **레시피:** SIR(타깃−간섭) 5~20dB 균등 위주 + 전체 ~10%는 0~5dB 하드.
  **부분 겹침(onset/offset) 위주, full-overlap 없음.** 시드 고정(`seed=`), test 스플릿(=간섭 풀) 커밋.
- **모델 전체성:** 프로덕션 모델은 `openai/whisper-base` **full fine-tuning**
  (whisper-tiny 아님, LoRA 아님 — README 구버전 기재에 의지 말 것. **코드가 진실**).
  → `feat/model-v2` 브랜치에서는 이 항목만 `openai/whisper-small` 로 대체된다(아래 "model-v2 워크스트림").
- **평가:** 다화자 조건 자모/문자 손실 오류율 + 깨끗한 발화 절대 무회귀. **DER 사용 금지.**
  재학습마다 **noise-only 환각 시 avgLogProb 를 앱 confidenceFloor(-0.8)와 대조**해 마진 기록
  (환각 확신도는 재학습마다 움직임 — `docs/phase0-findings.md` §5).
- **하드코딩 금지:** 확률·SIR·임계값은 생성자 인자/CLI/env(`COMPETING_PROB`)로 분리.
- 재학습 후 macOS 에서 `./convert_to_coreml.sh` (coremltools) → WhisperKit CoreML 교체,
  가중치는 Git LFS.

### 실행

```bash
# 서버 원샷 (경쟁 화자 + babble 포함): 기본 COMPETING_PROB=0.3, BABBLE_PROB=0.3
# 옵션 COMPETING_OWN_RIR_PROB>0 → 간섭 화자를 타깃과 다른 RIR 로(공간 분리, 플랜 §7 옵션)
COMPETING_PROB=0.3 BABBLE_PROB=0.3 ./run_server_pipeline.sh
# 직접 호출
python finetune_whisper.py --json_dir zeroth_dataset --apply_g2p \
    --competing_prob 0.3 --babble_prob 0.3 ...
# 단위 테스트
python test_competing_speaker.py && python test_babble.py

# §9 다화자 평가 (재학습 전후 대조): comp_sir*/babble_snr* 조건 + 자모 손실 오류율(JER)
python diagnose_farfield_baseline.py --model_path best_model_vocab_e/best \
    --json_dir zeroth_dataset --apply_g2p --num_samples 200 \
    --competing_sir_list 0,5,10,15,20 --competing_overlaps 0.5,1.0 \
    --babble_snr_list 0,5,10
```

### babble(웅성거림) 증강 — 경쟁 화자와의 구분

실기기 테스트(쇼핑몰·영상 재생음)에서 확인된 갭 대응. 경쟁 화자(1인·부분 겹침·
타깃 우세 SIR)와 달리, **held-out 화자 3~7명을 등파워 합산**한 확산 배경을 SNR
0~15dB(일부 -5~0dB 하드)로 **전 구간**에 깐다. MUSAN speech 금지 원칙은 유지 —
babble 도 같은 held-out(test) 풀에서 합성하므로 라벨 무결성이 자동 보장된다.

### 필수 테스트 (`test_competing_speaker.py`, `test_babble.py`)

- 라벨 무결성: 믹싱이 타깃을 제거/치환하지 않고 더하기만 함(경쟁: 겹침 밖 바이트 동일)
- SIR/SNR 분포: 복원 값이 설정 범위 안 + 하드 비율이 p_hard_* 에 수렴
- 경쟁: full-overlap 없음 / babble: 화자 수 K 가 범위 안
- 소스 풀 부족 시 자동 비활성(무개입)

### 리포 구조

- **현역 체크포인트는 `best_model_vocab_e/best` 하나**(→ `Whisper_CoreML_Model` 로 변환·탑재).
  재학습·평가·변환 스크립트 기본값이 모두 여기를 가리킨다.
- 구버전 체크포인트(`best_model`, `best_model_whisper`, `best_model_zeroth_aug`,
  `best_model_vocab`, `finetuned_model_lora`), AIHub 구음장애 1회성 검증 스크립트,
  legacy 파이프라인, 과거 평가 산출물은 **`archive/`** 로 이동했다 (`archive/README.md` 에 계보표).
  아카이브 스크립트 실행 시 공용 모듈 import 때문에 루트에서 `PYTHONPATH=.` 필요.

### 컨벤션

- 브랜치: `feat/competing-speaker-aug`
- 커밋: `feat:`/`fix:` 접두. 커밋에 Co-Authored-By Claude 넣지 않음.

## model-v2 워크스트림 (whisper-small + CTC 자모 헤드)

목적: 틀린 발음을 틀린 대로 적는 발음 전사 모델(구어로 소통하는 청각장애인 대상)로 다시 만든다.
현행 모델은 "정상 발음 → 표준 발음 표기"만 배웠고, 오발음 보존은 측정된 적이 없다.
기준 문서: `docs/model-v2-plan.md` (판정 기준·시험셋·데이터·단계). 환경 실측: `docs/model-v2-env.md`.
브랜치: `feat/model-v2`. 학습 장비: RTX 4060 Laptop 8GB(`docs/local-setup.md`). 옛 실측 기준은 RTX 3080 서버.

### 기존 절대 원칙과의 관계

- **대체되는 것 (이 브랜치 한정):** "프로덕션 모델은 `openai/whisper-base`"
  → **`openai/whisper-small` 원본에서 새로 full fine-tuning + CTC 자모 헤드**.
  LoRA 아님. 현행 `best_model_vocab_e/best` 가중치를 이어받지 않는다(gTTS 학습분 비상속, 계획서 §3.2).
  현행 base 모델은 기준선 비교 대상이자 구형 기기(A12·A13) 분기 후보로 남긴다.
  (설계안 5 는 whisper-base 에 v2 데이터로 다시 학습하는 별도 대조군이다.)
- **그대로 적용되는 것:** 위 절대 원칙의 나머지 전부.
  - 라벨 무결성(타깃 화자 전사만, 증강기는 오디오만 입출력)
  - held-out 간섭 화자(Zeroth test 풀, MUSAN speech 금지)
  - 증강 순서(경쟁 화자 → RIR → MUSAN → SpecAugment, babble 포함)
  - 평가 게이트(깨끗한 발화 무회귀, DER 금지, 재학습마다 noise-only 환각 avgLogProb 와
    `confidenceFloor`(-0.8)의 마진 기록)
  - 하드코딩 금지(확률·SIR·임계값·CTC 가중치 λ 는 생성자 인자/CLI/env)
- `finetune_whisper.py` 상단의 `torch.backends.cudnn.enabled = False` 는 옛 서버의 CUDA/cuDNN 불일치
  우회다. 로컬에서도 그대로 둔다. 꺼 둔 비용은 작다(`docs/model-v2-env.md` §6).

### 라벨 규약 v2 (계획서 §3.1 요약)

JSONL 기존 필드(`wav_path`, `transcript`, `label`, `duration`)에 아래를 더한다.

| 필드 | 뜻 |
|---|---|
| `transcript` | 의도한 문장(정서법) |
| `canonical` | 기대 발음 = G2P(`transcript`) |
| `label` | 학습 타깃 = 들린 대로의 한글 음절열 |
| `label_type` | `g2p` / `human_asheard` / `synthetic_asheard` / `pseudo` |
| `source`, `speaker_id` | 소스 이름, 화자 ID |

1. G2P 로 `label` 을 만드는 것은 `label_type=g2p`(정상 발화)뿐이다. 어절 단위 규약은 유지한다.
2. 들린 대로 라벨이 있는 소스는 그 라벨을 **덮어쓰지 않는다.** 현행 `--apply_g2p` 는 `transcript` 에서
   라벨을 다시 만들어 들린 대로 라벨을 지운다. v2 로더가 `label_type` 으로 분기하기 전에는
   들린 대로 라벨이 있는 데이터에 `--apply_g2p` 를 쓰지 않는다.
3. B1(AI Hub 71469): 음소열을 음절로 조합해 `label` 을 만든다. G2P 미적용.
4. C2(AI Hub 71434): `form` 의 `(발음)/(철자)` 이중 표기를 해석한다. 이중 표기 밖은 정서법이라 G2P.
5. KsponSpeech 의 불명확 발음 `*` 표시 발화는 학습에서 뺀다.
   (현행 `prepare_kspon.py` 는 `*` 기호만 지우고 발화를 남긴다 — v2 전처리에서 바꿀 것.)

### 분리 규칙 (계획서 §2 요약)

- 시험셋(T1~T5)은 학습보다 먼저 만들고, 학습 데이터와 **화자 단위로 배타적**이어야 한다.
- T2(합성 오발음)는 추가로 **문장·단어 단위, TTS 엔진 단위**로도 배타적이다.
  평가용 TTS 엔진은 학습에 쓰지 않는다. 학습용 TTS 는 상업 이용 가능한 엔진만
  (`docs/datasets-and-licenses.md` — gTTS·MMS·XTTS 불가).
- T3a 에 쓴 화자의 발화는 의사 라벨(C′) 학습에도 쓰지 않는다.
- "개선" 판정은 같은 시험셋에서 잰 현행·공개 모델 기준선과 비교한다. 지표 하나만 좋아지면 통과가 아니다.

### AI Hub 데이터 — 커밋·반출 금지

- AI Hub 데이터(KsponSpeech, 71469, 608, 71434)는 **원본이든 가공본이든 커밋하지 않는다.**
  wav·jsonl·라벨·화자 메타 등 발화 단위 파생물을 모두 포함한다. 사용자의 학습 PC 두 대 밖으로 내보내지 않는다(클라우드·메신저 금지).
  반출 대상은 모델 가중치뿐이다. 집계 통계(혼동 행렬 등)는 커밋 전에 사람이 확인한다.
- 경로 규칙(모두 `.gitignore` 처리됨): AI Hub 원본 `aihub_raw/`, v2 가공 데이터·시험셋 `data_v2/`,
  결과·실측 `results_v2/`, 실험·절제 체크포인트 `ckpt_v2/`, 안심존 반입 묶음 `safezone_bundle*/`.
  새 데이터 경로를 만들 때는 `.gitignore` 에 먼저 추가한다.

### 실행 (Phase 0)

```bash
# (학습 서버, conda activate mingly, GPU 가 비어 있을 때) 전체 절차는 docs/model-v2-env.md §7
# whisper-small 전체 미세조정 메모리·속도 실측 (배치 4/8/16 × fp16 × GC 켬/끔, 조합별 별도 프로세스)
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python bench_train_memory.py \
    --json_dir ~/mingly_workspace/Voice-Model-Test/zeroth_dataset --apply_g2p
# → results_v2/env_bench/<시각>/summary.md, cuDNN 진단 포함
```

### 실행 (Phase 1 — 평가 도구·기준선)

지표 정의(L1/L2 자모, 보존·은폐·오인식)·매니페스트 규약·서버 절차 전문: `docs/model-v2-eval.md`.
모든 v2 학습의 합격 판정은 이 도구로 같은 시험셋에서 현행·공개 모델과 비교한다.

```bash
python test_v2_metrics.py            # 지표 단위 테스트 (torch 불필요, 편집 PC 에서도 가능)
# (서버) T1 매니페스트 → 기준선. 시험셋은 data_v2/testsets/<ID>.jsonl, 없으면 건너뜀
python make_testset_t1.py --require_g2pk --zeroth_dir ~/mingly_workspace/Voice-Model-Test/zeroth_dataset
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python eval_v2.py --run_name <날짜> \
    --noise_root ~/mingly_workspace/data/musan/noise \
    --model_path current=$HOME/mingly_workspace/Voice-Model-Test/best_model_vocab_e/best
# → results_v2/eval/<날짜>/summary.md · 새 체크포인트: --models current,v2a --model_path v2a=<경로>
```

### 실행 (Phase 3 — 하이브리드 모델·A 단계)

구조·CTC 어휘·저장 형식·데이터·합격 판정·서버 절차 전문: `docs/model-v2-train.md`.

- 학습은 `train_v2.py`(`finetune_whisper.py` 아님). 라벨은 `label_type` 으로 분기한다: `g2p` 만 G2P 로 다시 만들고,
  들린 대로 라벨(`human_asheard`·`synthetic_asheard`·`pseudo`)은 그대로 쓴다. label_type 없는 옛 매니페스트는
  `--legacy_as_g2p` 일 때만 받는다.
- KsponSpeech 는 `prepare_kspon_v2.py` 매니페스트(`data_v2/kspon`, `*`·`u/` 발화 제외)만 받는다. 현행 `kspon_dataset` 을 넣으면 멈춘다.
- 체크포인트 `best/` 는 표준 Whisper 폴더 + `ctc_head.safetensors`·`ctc_head.json`. 변환·평가 스크립트가 그대로 읽는다.
  CTC 헤드 출력 평가는 `eval_v2.py --model_path <이름>=ctc:<경로>`.
- λ(`--ctc_weight`, env `CTC_WEIGHT`, 기본 0.3), GC(`--grad_ckpt`, 기본 켬)는 인자다.

```bash
python test_ctc_jamo.py              # CTC 어휘 단위 테스트 (torch 불필요)
PYTHONNOUSERSITE=1 python test_whisper_ctc.py   # (서버) 모델 단위 테스트, CPU 몇 초
# (서버) KsponSpeech v2 → 드라이 런 → 배선 점검 → 본 학습 → 평가: docs/model-v2-train.md §6
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python train_v2.py --require_g2pk --legacy_as_g2p \
    --sources $Z=1,data_v2/kspon=1 --val_jsonl $Z/validation.jsonl --interferer_jsonl $Z/test.jsonl \
    --noise_root <musan/noise> --rir_root <RIRS_NOISES/simulated_rirs> --output_dir ckpt_v2/A
```

### Phase 4 (진행 중) — A·T2·B2·B′ 완료 → 앱 폴백 설정·A-λ0

A 를 다시 학습했다(2026-12-30, `ckpt_v2/A/best`, 결과 `docs/model-v2-train.md` §9). T1 CER 0.017, T5 는 전 조건에서 current 보다 낫다.
noise-only 환각은 앱과 같은 디코딩(첫 토큰 종료 허용)에서 0% 다. `eval_v2.py` 는 종료 허용(앱)과 종료 금지(옛 기준)를 함께 내고, **판정은 종료 허용으로 한다.**
새 T2(401개)와 기준선도 끝났다(2026-12-31): 디코더 L2 은폐 A 21.0%·current 23.1%, 보존 A 39.5%·current 38.6%.
B′ 도 끝났다(2026-12-31, 결과 `docs/model-v2-train.md` §10). **최종은 `ckpt_v2/Bp/step10000` + 압축률 폴백이고 판정을 모두 통과했다**: L2 은폐 8.8%·보존 62.4%, T1 CER 0.015.
`ckpt_v2/Bp/best`(5,000스텝)는 T5 babble 이 미충족이라 쓰지 않는다. 선택 기준은 그 결과를 본 뒤에 바꿨다(§10-5).
**앱에서 폴백을 켜야 이 값이 나온다**(지금은 꺼져 있다. 설정은 `docs/model-v2-eval.md` §6). 평가도 `eval_v2.py --fallback` 으로 잰다.
남은 것: 앱 폴백 설정과 기기 확인, T2 50개 청취(라벨 노이즈), A-λ0 대조군(나중에).
결정·절차·판정 기준은 `docs/model-v2-b-plan.md` 를 먼저 읽는다. AI Hub 71469(B1)는 보류다.

- B 단계 옵션: `--mix "A=5,B2=2"`(이때 `--sources` 는 그룹=경로, `--max_steps` 필수), `--val_b2_jsonl`, `--best_metric eval_select`.
- `train_v2.py` 의 best 는 B2 validation 의 디코더 **보존율**이 가장 높은 체크포인트다(은폐율 아님, 2026-12-29 결정). 최종 선택은 폴백을 켜고 다시 본다(`docs/model-v2-b-plan.md` Q4 개정). CER 기준은 `--init_model` 의 `train_v2_meta.json` 에서 읽는다. 숫자를 코드에 적지 않는다.
- 옛 T2 의 수치(은폐 A 21.2% 등)를 새 T2 의 수치와 직접 비교하지 않는다.

```bash
python test_train_v2.py              # 샘플러·라벨 분기·검증 지표·Trainer 배선 (CPU, 약 10초)
```

### 실행 (Phase 2 — 합성 오발음 B2·T2)

교란 유형·기록 형식·충실도 필터·분리 규칙·서버 절차 전문: `docs/model-v2-synth.md`.

- 학습용 TTS 엔진은 `mispron_synth.ENGINE_LICENSES` 에서 `train_ok` 인 것만 쓴다(지금은 melo).
  gtts·mms·xtts 를 학습용으로 주거나 학습·평가 엔진이 겹치면 생성기가 멈춘다. 새 엔진은 라이선스를
  `docs/datasets-and-licenses.md` 에 먼저 적고 등록한다.
- T2(시험)를 먼저 만들고, B2 만 다시 만들 때는 `--make train --t2_manifest <T2.jsonl>` 로 그 T2 와 배타를 지킨다.
- 시험은 발화당 교란 1개, 학습은 0~3개(0개 필수). 유형 확률·개수 분포·필터 기준은 `configs/synth_mispron.json`.
- 엔진 확정 전 T2 는 `data_v2/testsets/` 에 설치하지 않는다(`--install_t2` 는 확정 후).
- 끊어 읽기(`segmented`)는 쓰지 않는다(사람 청취 20/20 부자연, 2026-12-03).
- T2 는 전수 청취 대신 무작위 50개 표본 청취로 라벨 노이즈를 재고(`t2_audit.py sheet` → `apply`),
  평가 요약에 은폐율 바닥값으로 적는다. 은폐율 절댓값은 이 바닥값 없이 해석하지 않는다.

```bash
python test_mispron_synth.py         # 교란기·분리 규칙 단위 테스트 (torch 불필요)
# (서버) 텍스트 단계만 → 합성까지. 결과·확인용 표본: data_v2/synth_mispron/<run>/{summary.md,review/}
Z=$HOME/mingly_workspace/Voice-Model-Test/zeroth_dataset
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python make_synth_mispron.py --require_g2pk \
    --train_engines melo --eval_engines gtts --n_train 300 --n_test 300 \
    --lexicon_jsonl $Z/train.jsonl,$Z/test.jsonl --run_name <이름> [--text_only]
```

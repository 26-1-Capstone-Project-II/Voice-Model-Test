# model-v2 학습 (Phase 3 — 하이브리드 모델, A 단계)

> **2026-12-29:** 학습 서버를 더 쓸 수 없다. 아래 서버 절차는 로컬 WSL2 에서 같은 경로로 실행한다(`docs/local-setup.md`).
> A 는 다시 학습한다. 현재 절차와 순서는 `docs/model-v2-b-plan.md` §4 를 따른다. §8 은 잃어버린 옛 A 의 기록이다.

- 작성일: 2026-12-03
- 기준 문서: `docs/model-v2-plan.md` §4(모델)·§5(학습 단계)·§7(Phase 3), 메모리 근거 `docs/model-v2-env.md` §5
- 상태: 옛 A 학습·평가 완료(§8). 로컬에서 다시 학습할 예정이다.

| 파일 | 내용 |
|---|---|
| [ctc_jamo.py](../ctc_jamo.py) | CTC 어휘(69개)·라벨 → 타깃·실제 길이 프레임 수·greedy 디코딩 (torch 불필요) |
| [whisper_ctc.py](../whisper_ctc.py) | `WhisperCTC` (Whisper + CTC 헤드), 손실, 표준 형식 내보내기·불러오기 |
| [train_v2.py](../train_v2.py) | v2 학습 (label_type 분기 로더, 소스 혼합, 원칙 검사, 손실 구성요소 로그) |
| [prepare_kspon_v2.py](../prepare_kspon_v2.py) | KsponSpeech A2 매니페스트 (`*` 발화 제외, 라벨 규약 v2) |
| [test_ctc_jamo.py](../test_ctc_jamo.py) | 어휘·인코딩·디코딩 테스트 (편집 PC 에서도 실행) |
| [test_whisper_ctc.py](../test_whisper_ctc.py) | 모델 테스트 (작은 무작위 설정, CPU, 서버에서 실행) |

---

## 1. 모델

`openai/whisper-small` 전체 미세조정 + 인코더 위 CTC 자모 헤드. LoRA 아님. 현행 `best_model_vocab_e` 가중치를 이어받지 않는다.

```
log-mel (80×3000) → Whisper 인코더 → 은닉 (1500×768, 20 ms 프레임) ─┬→ 디코더 → 음절 토큰 (CE)
                                                                     └→ Dropout → Linear(768→69) → CTC
손실 = (1 − λ)·CE + λ·CTC        λ = --ctc_weight (기본 0.3, env CTC_WEIGHT). λ=0 이면 현행 구조와 같다.
```

- **CTC 입력 길이:** 30초 패딩이 아니라 증강을 마친 실제 오디오 길이로 정한다.
  mel 프레임 `ceil(샘플/160)`(최대 3000) → 인코더 `ceil(mel/2)`(최대 1500). 1초 = 50 프레임.
- **CTC 어휘(69):** blank, 어절 경계 `|`, 초성 19(ㅇ 포함), 중성 21, 종성 27(`_ㄱ` 처럼 접두, 겹받침 포함).
  평가 도구의 **L2 토큰과 같은 집합**이다. 그래서 CTC 출력을 변환 없이 L2 로 채점한다.
  예: `먹어 봐` → `ㅁ ㅓ _ㄱ ㅇ ㅓ | ㅂ ㅘ`. 계획서 §4 의 "jamo_utils.py 재사용"은 분해 함수(`decompose`)를 쓰는 것으로 했다.
  기존 `build_jamo_vocab()` 은 초성·종성을 구분하지 않아(57개) 쓰지 않았다.
- 한글 음절이 아닌 문자(숫자·영문·구두점)는 CTC 타깃에서 빠지고 디코더 라벨에는 남는다. 학습 시작 로그에 버린 글자 수가 나온다.
- CTC 는 fp32 로 계산하고(`log_softmax` 전 `.float()`), `reduction="mean"`(타깃 길이로 나눔), `zero_infinity=True`.
  정렬이 불가능한 샘플(필요 프레임 > 실제 프레임)은 기울기 0 이 된다. 그 비율을 시작 로그에 적는다.
- 소음만 클립(빈 라벨)은 CTC 타깃이 비어 "전부 blank"를 배운다.

### 저장 형식

`<output_dir>/best/` 는 표준 Whisper 폴더다. 변환 스크립트(`convert_to_coreml.sh`)와 평가 도구가 그대로 읽는다.

| 파일 | 내용 |
|---|---|
| `config.json`, `generation_config.json`, `model.safetensors`, processor 파일 | `WhisperForConditionalGeneration` (architectures 도 일반 Whisper) |
| `ctc_head.safetensors` | `weight` [69, 768], `bias` [69] |
| `ctc_head.json` | 어휘, 어휘 지문, 입력(인코더 마지막 은닉), 프레임 계산식, λ, best 지표 |
| `train_v2_meta.json` | 인자, 데이터 구성, G2P 지문, 메모리 최대치, 로그 이력, 커밋 |

중간 체크포인트(`checkpoint-*`)는 CTC 헤드를 `model.safetensors` 안에 함께 둔다(이어 학습·best 선택용). 반출·변환에는 `best/` 만 쓴다.
CTC 헤드 파일의 어휘 지문이 코드와 다르면 불러오지 않고 멈춘다.

앱 적용 2단계(계획서 §4) 중 1단계(디코더 출력만)는 이 폴더를 그대로 변환하면 된다. 2단계(CTC 헤드 CoreML)는 Phase 7.

---

## 2. 데이터 (A 단계)

| 소스 | 매니페스트 | 라벨 | 배수 |
|---|---|---|---|
| A1 Zeroth train | 서버 `zeroth_dataset/train.jsonl` (label_type 없음) | `--legacy_as_g2p` → G2P(transcript) | 1 |
| A2 KsponSpeech | `data_v2/kspon/train.jsonl` (`prepare_kspon_v2.py`) | label_type=g2p → G2P(transcript) | 1 |
| 검증 | `zeroth_dataset/validation.jsonl` 500개 | G2P | — |
| 간섭 화자 풀 | `zeroth_dataset/test.jsonl` (held-out, = T1) | 없음 | — |

- **배수는 1:1 로 시작한다.** 원래 분량대로면 KsponSpeech 가 발화 수의 약 70%다(§8-1). `run_vocab_pipeline.sh` 의
  기본 배수(×3)를 쓰면 85%를 넘는다. 런 E 가 실제로 쓴 배수는 확인하지 않았다. 계획서에 A 단계 비율이 없다.
  `--sources` 에서 `경로=배수` 로 바꾼다.
- 외래어 TTS 셋(`loanword_dataset`, gtts·melo)은 A 에 넣지 않는다. 계획서 §5 의 A 데이터는 A1+A2 다.

### 라벨 분기 (`train_v2.load_source`)

| label_type | 라벨 |
|---|---|
| `g2p` | `G2P(transcript)` 를 지금 규약으로 다시 만든다(`g2p_label_cache`, 캐시 재사용) |
| `human_asheard`, `synthetic_asheard`, `pseudo` | 매니페스트의 `label` 그대로. G2P 를 적용하지 않는다 |
| 없음 | `--legacy_as_g2p` 일 때만 `g2p` 로 읽는다. 아니면 멈춘다 |

B 단계에서 B2(`synthetic_asheard`)를 `--sources` 에 더해도 라벨이 지워지지 않는다. `--apply_g2p` 같은 일괄 옵션은 없다.

### KsponSpeech v2 (`prepare_kspon_v2.py`)

- **현행 학습분과 같은 발화에서 고른다.** `prepare_kspon.py` 와 같은 순서·시드(42)로 섞고, 오디오가 있는 것만 남기고,
  `--max_utts 60000` 으로 자른 뒤 앞 4%(test·validation 몫)를 뗀 나머지다.
- **빼는 발화:** 전사에 `*`(불명확 발음, 계획서 §3.1 규칙 5)나 `u/`(알아들을 수 없는 발화)가 있는 발화.
  `u/` 는 계획서에 없는 추가다. 전사가 없는 말소리가 오디오에 남아 라벨이 오디오보다 짧아지기 때문이다.
  `--drop_markers "*"` 로 계획서 규칙만 적용할 수 있다. 다른 표시(`o/` 등)가 있는 발화 수는 `prep_meta.json` 에 센다.
- `train_v2.py` 는 `source=kspon` 레코드가 있는데 같은 폴더에 `prep_meta.json`(`*` 제외 기록)이 없으면 멈춘다.
  현행 `kspon_dataset` 을 실수로 넣는 것을 막는다.
- 출력은 AI Hub 파생물이다. `data_v2/` 는 gitignore 돼 있고 서버 밖으로 내보내지 않는다.

---

## 3. 시작 전 검사 (어기면 멈춘다)

| 검사 | 근거 |
|---|---|
| 간섭 화자 풀(Zeroth test)의 wav 가 학습·검증 발화와 겹치면 중단 | 간섭원은 held-out 화자 |
| MUSAN noise 나 RIR 이 0개면 중단 (`--allow_no_noise` 로만 우회) | 소음·잔향·소음만 클립이 조용히 빠지는 사고 (env §1) |
| `--require_g2pk` 에서 G2P 엔진이 g2pk 가 아니면 중단 | T1 정답과 같은 규약 |
| 학습 G2P 지문이 `data_v2/testsets/T1.meta.json` 의 지문과 다르면 중단 | 규약이 다른 라벨로 학습하면 T1 비교가 무의미 |
| label_type 이 없거나 모르는 값이면 중단 | 라벨 규약 v2 |
| GPU 가 2장 이상 보이면 중단 | DataParallel 에서 손실 구성요소 기록이 깨진다. `CUDA_VISIBLE_DEVICES=0` |

증강은 `augment.FarFieldAugmentor` 그대로다(경쟁 화자 → RIR → babble·MUSAN → 꼬리, SpecAugment 는 모델 안 mel 단계).
기본 확률은 `run_server_pipeline.sh` 와 같다(경쟁 화자 0.3, babble 0.3, 꼬리 0.3, long-form 0.3, 소음만 0.05).

**long-form 결합 수정.** 기존 `finetune_whisper.py` 는 발화를 이어 붙이다 30초를 넘기면 오디오를 잘랐는데 라벨은 그대로 두었다.
오디오에 없는 말이 라벨에 남는다. `train_v2.py` 는 `longform_window_sec=30` 을 켜서 창을 넘기는 발화는 붙이지 않는다.
기존 파이프라인(`finetune_whisper.py` 직접 실행)의 동작은 바꾸지 않았다(기본값 None).

---

## 4. 학습 설정 (A 단계)

| 항목 | 값 | 근거 |
|---|---|---|
| 출발점 | `openai/whisper-small` | 계획서 §4 |
| LR | 2e-5, 워밍업 5% | 계획서 §5 |
| 배치 | 8 × 누적 2 (유효 16), fp16, **GC 켬** | env §5: 배치 8 은 GC 없이 OOM, GC 켬 최대 할당 4.55 GiB |
| λ | 0.3, CTC 드롭아웃 0.1 | 계획서 §4 |
| 에폭 | 5, 조기 종료 인내 5회 평가 | 추정. 약 77k 발화 × 5 |
| 평가 | 에폭 절반마다 검증 500개 (loss + generate CER) | `finetune_whisper.py` 와 같은 주기 |
| best 선택 | `eval_loss_ce` (디코더 CE) | 앱 1단계는 디코더 출력만 쓴다. λ 가 달라도 같은 척도라 절제 실험과 비교된다 |

- 로그에는 `loss`(합) 와 함께 `loss_ce`·`loss_ctc`, 평가에는 `eval_loss_ce`·`eval_loss_ctc` 가 따로 나온다.
- 시간 추정: env 실측 18.5 샘플/s 기준 1에폭(약 77k) 70분 안팎, 5에폭 약 6시간 + 평가. CTC 헤드의 계산량은 무시할 만하다고 보지만 재지 않았다.
- **CTC 헤드를 더한 메모리는 배선 점검에서 잰다**(env §4 의 미확인 항목). `train_v2_meta.json` 의 `memory` 에 최대 할당·예약·할당 재시도가 남는다.

---

## 5. 합격 판정 (A 단계, 계획서 §5)

같은 시험셋·같은 시드로 `eval_v2.py` 에서 current 와 함께 잰다.

| 항목 | 기준 | current 기준선 |
|---|---|---|
| T1 CER (디코더) | current 이하 | 0.037 |
| T5 JER-L1 | current 보다 개선 (소음 0/5/10, babble 0/5/10) | 0.047 ~ 0.796 (eval §8-3) |
| noise-only | 환각 시 avgLogProb 와 −0.8 의 마진, 앱 노출 기록 | 앱 노출 2.0% (1/50) |
| T2 보존·은폐 (참고) | A 는 오발음을 학습하지 않는다. B 단계 비교용으로 기록만 | L2 보존 38.6%·은폐 23.1% |

- CTC 헤드 출력(`v2a-ctc`)은 같은 표에 따로 나온다. 확신도가 없어 앱 게이트 열은 비어 있다(—).
- noise-only 는 `--noise_only_clips 200` 으로 늘린다. 50클립은 2% 대 차이를 가르지 못한다(eval §8-7). 앞 50개는 기준선과 같은 클립이다.

---

## 6. 서버 절차

명령은 사용자가 SSH 로 실행한다. GPU 를 쓰기 전에 `nvidia-smi` 로 다른 학습이 없는지 확인한다. v2 worktree 에서 돈다.

### 6-1. 상태 확인 (먼저 이것만 실행하고 출력을 공유)

```bash
cd ~/mingly_workspace/Voice-Model-Test-v2 && conda activate mingly
nvidia-smi; tmux ls
git pull --ff-only origin feat/model-v2 && git log -1 --oneline
df -h ~ | tail -1
ls data_v2/testsets/
ls -la ~/mingly_workspace/Voice-Model-Test/kspon_dataset/.g2p_labels_*.json
head -c 300 ~/mingly_workspace/Voice-Model-Test/kspon_dataset/train.jsonl; echo
ls -d /data/KsponSpeech* ~/mingly_workspace/data/*[Kk]spon* /hdd/*[Kk]spon* 2>/dev/null
find / -name "train.trn" 2>/dev/null | head -5
```

KsponSpeech 원본(.pcm 루트)과 `train.trn` 위치를 여기서 찾는다. 런 E 를 만들 때 `KSPON_AUDIO_ROOT`·`KSPON_TRN` 으로 준 경로다.

### 6-2. 단위 테스트

```bash
python test_ctc_jamo.py && python test_v2_metrics.py && PYTHONNOUSERSITE=1 python test_whisper_ctc.py
```

### 6-3. KsponSpeech v2 (CPU, GPU 불필요)

```bash
KSPON_AUDIO_ROOT=<6-1 에서 찾은 .pcm 루트>
KSPON_TRN=<6-1 에서 찾은 train.trn>
mkdir -p data_v2/kspon
# 런 E 의 G2P 라벨 캐시를 옮겨 재계산을 건너뛴다. 파일 이름에 규약 지문이 있어 규약이 다르면 쓰이지 않는다
cp ~/mingly_workspace/Voice-Model-Test/kspon_dataset/.g2p_labels_*.json data_v2/kspon/ 2>/dev/null
PYTHONNOUSERSITE=1 python prepare_kspon_v2.py --require_g2pk \
    --audio_root "$KSPON_AUDIO_ROOT" --trn "$KSPON_TRN" --output_dir data_v2/kspon
python -c "import json; m=json.load(open('data_v2/kspon/prep_meta.json')); print({k: m[k] for k in ('n_selected_legacy','n_train_share','n_written','hours','dropped','utts_with_marker','g2p_signature')})"
```

wav 를 새로 쓴다(약 7GB). `n_selected_legacy` 가 현행 KsponSpeech 총 발화 수(train+validation+test)와 같으면 같은 부분집합을 고른 것이다.

### 6-4. 드라이 런 (데이터·라벨·검사만, GPU 불필요)

```bash
Z=$HOME/mingly_workspace/Voice-Model-Test/zeroth_dataset
D=$HOME/mingly_workspace/data
COMMON="--require_g2pk --legacy_as_g2p --sources $Z=1,data_v2/kspon=1 --val_jsonl $Z/validation.jsonl \
  --interferer_jsonl $Z/test.jsonl --noise_root $D/musan/noise --rir_root $D/RIRS_NOISES/simulated_rirs"
PYTHONNOUSERSITE=1 python train_v2.py $COMMON --dry_run --output_dir ckpt_v2/A
```

확인할 것: 소스별 개수·시간, `legacy_as_g2p` 수, 구성비, "간섭 화자 풀 … 겹침 없음", CTC 정렬 불가 비율, 증강 `noise_files=930 rir_files=60000`.

### 6-5. 배선 점검 (GPU, 약 10분)

```bash
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python train_v2.py $COMMON --output_dir ckpt_v2/smoke \
    --max_samples 800 --max_steps 60 --eval_steps 30 --max_val 32 --logging_steps 10
python -c "import json; m=json.load(open('ckpt_v2/smoke/train_v2_meta.json')); print(m['memory'], m['best']); [print(h) for h in m['log_history'] if 'eval_loss' in h]"
ls ckpt_v2/smoke/best
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python eval_v2.py --run_name v2-smoke --testsets T1 --num_samples 20 \
    --noise_snr_list "" --babble_snr_list "" --noise_only_clips 4 --noise_root $D/musan/noise \
    --models smoke,smoke-ctc --model_path smoke=ckpt_v2/smoke/best --model_path smoke-ctc=ctc:ckpt_v2/smoke/best
```

확인할 것: 로그에 `loss_ce`·`loss_ctc`·`eval_loss_ce` 가 나오는지, `best/` 에 `ctc_head.safetensors` 가 있는지,
평가 두 모델이 모두 "평가"로 돌았는지(60스텝이라 출력 품질은 보지 않는다), 메모리 최대 할당.

### 6-6. A 단계 학습 (tmux)

```bash
tmux new -s v2_train
cd ~/mingly_workspace/Voice-Model-Test-v2 && conda activate mingly
# 6-4 의 Z, D, COMMON 세 줄을 이 셸에서 다시 친다
mkdir -p ckpt_v2
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python train_v2.py $COMMON --output_dir ckpt_v2/A 2>&1 | tee ckpt_v2/A.log
# 빠져나오기 Ctrl-b d / 다시 보기 tmux attach -t v2_train
# 끊겼으면 같은 명령에 --resume_from_checkpoint ckpt_v2/A/checkpoint-<마지막 번호>
```

### 6-7. 평가 (학습이 끝난 뒤)

```bash
CUR=$HOME/mingly_workspace/Voice-Model-Test/best_model_vocab_e/best
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python eval_v2.py --run_name v2a-<날짜> \
    --noise_root $HOME/mingly_workspace/data/musan/noise --noise_only_clips 200 \
    --models current,v2a,v2a-ctc --model_path current=$CUR \
    --model_path v2a=ckpt_v2/A/best --model_path v2a-ctc=ctc:ckpt_v2/A/best
cat results_v2/eval/v2a-<날짜>/summary.md
```

공유할 것: `summary.md`, `ckpt_v2/A/train_v2_meta.json` 의 `memory`·`best`·`sources`·`ctc_train`(로그 이력은 길어서 빼도 된다).
`results_v2/eval/*/rows/` 는 T1·T2 만이면 AI Hub 파생물이 아니지만, 커밋하지 않는다.

---

## 7. 확인하지 못한 것

- 모든 수치. 이 문서의 시간·메모리는 Phase 0 실측(CTC 헤드 없음)에서 옮긴 추정이다.
- `test_whisper_ctc.py` 와 학습 경로는 편집 PC 에 torch 가 없어 돌려 보지 못했다. 6-2·6-5 가 첫 실행이다.
- λ=0.3 의 적절성. 절제(λ=0)는 계획서상 B 단계(Phase 4)에서 한다.
- KsponSpeech `u/`·`o/` 표시의 정확한 정의는 원 전사 규칙 문서로 확인하지 않았다(`prepare_kspon.py` 주석 기준).
- CTC 헤드 출력의 소음 환각률. 확신도가 없어 앱 게이트 대조는 하지 않는다.

---

## 8. 결과

### 8-1. 데이터 준비 (2026-12-03, 서버)

- 원본: `~/mingly_workspace/Voice-Model-Test/10.한국어음성/train.trn` 과 같은 폴더의 오디오. 이 경로에서 고른 선택은
  런 E 의 `kspon_dataset` train 56,832개와 번호·전사가 모두 일치했다. `/hdd/.../KsponSpeech_01_extracted` 는
  풀린 범위가 달라 같은 시드로도 다른 발화가 뽑힌다(일치 0개). 쓰지 않는다.
- KsponSpeech v2: 현행 선택 60,000 중 train 몫 57,600 → **51,382개, 74.32시간.**
  제외: `*` 4,678, `*`+`u/` 163, `u/` 만 727, 전사 불량 367, 길이 283.
- 드라이 런: train 73,145개(KsponSpeech 70.2%, Zeroth 29.8%), 검증 500, 간섭 풀 457(겹침 없음),
  CTC 정렬 불가 0개, CTC 타깃에서 뺀 비한글 문자 80,909자(구두점 등), 최대 28.5 토큰/초,
  증강 noise 930·RIR 60,000. G2P 규약 지문 `397acda17d3b5dfb`.

### 8-2. A 단계 학습 (2026-12-03~04, 서버, 코드 `a18bea3`)

- 22,860스텝(5에폭), 6시간 58분, 14.6 샘플/s. 최대 할당 5.48 GiB, 예약 8.77 GiB, 할당 재시도 0.
- best = 마지막 체크포인트(22850, 검증 eval_loss_ce 0.018, CER 0.0071). 끝까지 나아지고 있었다.
- 초반 약 150스텝 동안 loss_ctc 가 145 안팎이다가 7 → 3.2 로 내려갔다. 그동안 loss_ce 는 2.85 → 1.15 로 꾸준히 내려가고
  grad_norm 최대 73 이었다(워밍업 구간). CTC 급등이 디코더 학습을 방해한 흔적은 없다.

### 8-3. A 단계 평가 (`results_v2/eval/v2a-20261204`, 코드 `a18bea3`)

`v2a` = 디코더 출력(앱 1단계), `v2a-ctc` = 같은 체크포인트의 CTC 헤드 greedy 출력.

| 지표 | current | v2a | v2a-ctc |
|---|---:|---:|---:|
| T1 CER | 0.037 | **0.015** | 0.101 |
| T1 JER-L2 | 0.025 | **0.012** | 0.054 |
| T5 JER-L1 noise 10 / 5 / 0 dB | 0.047 / 0.096 / 0.154 | **0.015 / 0.026 / 0.074** | 0.071 / 0.093 / 0.134 |
| T5 JER-L1 babble 10 / 5 / 0 dB | 0.064 / 0.188 / 0.796 | **0.025 / 0.053** / 0.437 | 0.083 / 0.150 / **0.399** |
| noise-only 200클립: 환각률 · 앱 노출 | 43.0% · 3.0% | **0% · 0%** (전부 `.`) | 0% (전부 빈 출력) |
| T2 L2 보존 · 은폐 | 38.6% · 23.1% | 37.6% · 21.2% | **61.4% · 4.2%** |
| T2 L1 보존 · 은폐 | 40.4% · 21.4% | 40.2% · 20.1% | **64.6% · 3.6%** |

**판정 (계획서 §5 A 행): 통과.**
- T1 CER 이 current 이하다(0.015, 약 40%).
- T5 는 6개 조건 모두 current 보다 낮다. 다만 babble 0dB 는 0.437 로 여전히 쓸 수 있는 수준이 아니다.
- noise-only 는 200클립 모두 글자 없이 `.` 만 냈다. 환각이 없어 "환각 시 avgLogProb" 와 마진은 정의되지 않는다.
  current 는 같은 200클립에서 앱 노출 3.0%(6/200)다.

**읽은 점.**
1. **CTC 헤드는 오발음을 학습하지 않았는데도 은폐율이 라벨 노이즈 바닥(약 4%)까지 내려갔다.**
   - 같은 인코더 위의 디코더는 21.2% 를 은폐했다. 계획서 §4 의 가설("디코더는 아는 단어 쪽으로 끌린다")과 맞는 결과다.
   - 단서 하나: T2 는 독립 CTC 음소 모델(slplab-mfa)로 충실도를 걸렀다. 프레임 단위 인식기에 유리한 발화가 남았을 수 있다.
   - 단서 둘: T2 는 TTS 의 깨끗한 음성이다. 실제 사람 발화(T4·T3)에서 다시 봐야 한다.
2. **CTC 헤드는 깨끗한 정상 발화에서 디코더보다 크게 나쁘다**(T1 CER 0.101).
   - 오류 상위는 ㅎ 삭제 114, ㄴ 삭제 96, ㅔ↔ㅣ, ㅜ→ㅗ, ㅘ→ㅏ 다.
   - 일부는 G2P 정답이 실제 발음과 다른 자리(ㅎ 약화 등)일 수 있으나 확인하지 않았다(추정).
3. **디코더의 T2 수치는 current 와 거의 같다**(은폐 21.2% 대 23.1%). A 는 G2P 라벨만 배웠으니 예상대로다.
   B 단계(B1·B2)의 비교 기준이 된다.
4. **babble 0dB 에서는 CTC 헤드(0.399)가 디코더(0.437)보다 낫다.** 디코더가 배경 화자의 말을 받아 적는 경우로 보이나
   발화 단위로 확인하지 않았다.

# model-v2 학습 (Phase 3 — 하이브리드 모델, A 단계)

> **2026-12-29:** 학습 서버를 더 쓸 수 없다. 아래 서버 절차는 로컬 WSL2 에서 같은 경로로 실행한다(`docs/local-setup.md`).
> 현재 절차와 순서는 `docs/model-v2-b-plan.md` §4 를 따른다. §8 은 잃어버린 옛 A 의 기록이고, **다시 학습한 A 의 결과는 §9** 다.

- 작성일: 2026-12-03
- 기준 문서: `docs/model-v2-plan.md` §4(모델)·§5(학습 단계)·§7(Phase 3), 메모리 근거 `docs/model-v2-env.md` §5
- 상태: 옛 A 학습·평가 완료(§8). 로컬 재학습·평가 완료(§9, 2026-12-30). B′ 학습·평가 완료(§10, 2026-12-31). **B′ 최종은 10,000스텝 + 압축률 폴백이다(§10-5, 판정 모두 통과).**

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
| noise-only | 종료 허용(앱)의 환각률·앱 노출과 환각 시 avgLogProb·−0.8 의 마진 기록. 종료 금지(옛 기준)는 옛 기록 비교용 | 종료 허용 0.5% (1/200), 종료 금지 43.0% |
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

---

## 9. 새 A 결과 (2026-12-30, RTX 4060 Laptop, 코드 `0b01b26`)

### 9-1. 데이터

KsponSpeech v2 51,223개(74.03시간) + Zeroth 21,763개(50.51시간) = 72,986개. 가공·전송 검증은 `local-setup.md` §5-1.
옛 A(51,382개, 74.32시간)와 규모는 비슷하지만 같은 발화라고 확인하지 않았다.

### 9-2. 학습

- 22,810스텝(5에폭), 약 14.5시간(대기 모드 제외). NaN 0, 할당 재시도 0.
- step 13,997 에서 사용자가 멈췄고 `checkpoint-13680` 에서 `--resume_from_checkpoint` 로 이어 갔다. 재개 전후 loss 는 이어졌다.
- best = step 22,800, 검증 eval_loss_ce 0.0203, CER 0.0070. 옛 A 처럼 끝까지 나아지고 있었다.
- 최대 할당 5.52 GiB, 예약 11.54 GiB(재개한 뒤 구간만 잰 값). 예약이 VRAM 8GB 를 넘었다. 시스템 메모리로 넘친 것으로 보인다(추정).

| 에폭 | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 | 4.5 | 5.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val CER | 0.0631 | 0.0356 | 0.0253 | 0.0183 | 0.0133 | 0.0152 | 0.0095 | 0.0090 | 0.0095 | 0.0070 |
| eval_loss_ce | 0.181 | 0.101 | 0.069 | 0.049 | 0.039 | 0.031 | 0.027 | 0.024 | 0.022 | 0.020 |

### 9-3. 평가 (`results_v2/eval/v2a-20261230`)

| 지표 | current | 옛 v2a (§8-3) | 새 v2a | 새 v2a-ctc |
|---|---:|---:|---:|---:|
| T1 CER | 0.037 | 0.015 | **0.017** | 0.103 |
| T1 JER-L2 | 0.025 | 0.012 | **0.013** | 0.055 |
| T5 JER-L1 noise 10 / 5 / 0 dB | 0.047 / 0.096 / 0.154 | 0.015 / 0.026 / 0.074 | **0.017 / 0.035 / 0.117** | 0.073 / 0.095 / 0.135 |
| T5 JER-L1 babble 10 / 5 / 0 dB | 0.064 / 0.188 / 0.796 | 0.025 / 0.053 / 0.437 | **0.024 / 0.054** / 0.449 | 0.084 / 0.152 / **0.397** |
| noise-only 200클립 환각률, **종료 허용(앱)** | 0.5% | 미측정 | **0%** | 0% |
| noise-only 앱 노출, **종료 허용(앱)** | 0% | 미측정 | **0%** | — |
| noise-only 환각률, 종료 금지(옛 기준) | 43.0% | 0% (전부 `.`) | 86.5% | 0% |
| noise-only 앱 노출, 종료 금지(옛 기준) | 3.0% | 0% | 4.0% | — |
| 새 T2 L2 보존 · 은폐 | 38.6% · 23.1% | (옛 T2: 37.6% · 21.2%) | 39.5% · 21.0% | **61.2% · 4.8%** |
| 새 T2 CER | 0.183 | — | 0.225 | **0.132** |

current 의 T1·T5·noise-only(종료 금지)는 옛 기록과 같다. 따라서 옛 A 와 새 A 를 직접 비교할 수 있다.
종료 허용 값은 `results_v2/eval/v2a-20261230-eot` 에서 같은 200클립으로 쟀다. 겹치는 1,971개 출력은 두 실행이 모두 같다.

**판정 (§5): 통과.**
- T1 CER 이 current 이하이고 T5 는 6개 조건 모두 current 보다 낮다.
- 앱과 같은 디코딩에서 소음 200클립은 모두 빈 출력이다.
- noise 0 dB 는 옛 A 보다 나쁘다(0.074 → 0.117). current(0.154)보다는 낫다.
  - 전반적으로 나빠진 것이 아니라 일부 발화에서 크게 틀린다. 오류가 많은 23개(457개의 5%)에 전체 오류의 65% 가 몰려 있다.
    발화별 JER-L1 중앙값은 0 이다. 오류율 50% 를 넘는 14개를 빼면 0.053 이다(current 는 30개, 빼면 0.107).
  - CTC 헤드는 같은 조건에서 고르게 틀린다(상위 5% 발화의 몫 19%, 50% 초과 5개).
  - 옛 A 와 왜 다른지는 알 수 없다. 옛 A 의 발화별 출력이 남아 있지 않다.

**종료 금지에서 환각률이 86.5% 로 나온 이유.** 모델이 아니라 평가 디코딩의 영향이다.
- Whisper 생성 설정 `begin_suppress_tokens = [220, 50257]` 이 첫 토큰의 종료(50257, EOT)를 막는다.
  새 A 는 소음 200클립 모두에서 종료를 1순위로 골랐다(확률 중앙값 1.000, 최솟값 0.385). 막혀 있어 차선 토큰인 `뭐지?`(133클립) 등을 냈다.
- 옛 A 의 0% 는 차선 토큰이 `.` 이어서 환각으로 세지 않은 결과로 보인다(추정. 체크포인트가 없어 다시 잴 수 없다).
- 종료를 허용해도 말소리 인식은 그대로다. T1 과 T5 6개 조건(각 457개)에서 빈 출력으로 바뀐 발화는 0개, 말소리의 종료 확률은 최대 0.020 이다.
  (T5 조건은 `eval_v2.py` 가 아니라 첫 토큰 확률만 보는 별도 점검으로 쟀다. 다음 전체 평가부터는 요약 표에 나온다.)
- On-Voice 앱은 `suppressBlank: false` 라 종료를 막지 않는다(2026-12-30 에 `main`·`dev`·`release` 확인, WhisperKit 0.18.0).
- 소음은 MUSAN 뿐이다. 실제 기기의 무발화 녹음은 재지 않았다.

**T2 기준선 (2026-12-31, `results_v2/eval/t2-baseline-20261231`, 401개).** B′ 의 비교 기준이다. 생성 결과는 `model-v2-synth.md` §9-5.
- 디코더의 은폐·보존은 current 와 구별되지 않는다(은폐 차이 −2.1%p, 95% CI −5.7~+1.4. 발화 단위 부트스트랩 2,000회).
  A 는 오발음을 배우지 않았으니 예상대로다.
- 디코더의 CER 은 current 보다 높다(+4.2%p, 95% CI +1.1~+9.1). 무의미 음절에서 차이가 가장 크다(0.389 대 0.280).
  한 발화는 정답의 9.8배 길이로 폭주했고 전체 오류의 10% 를 차지한다. 이것을 빼도 0.203 이다.
- CTC 헤드는 은폐가 current 보다 18.2%p 낮고(95% CI 14.3~22.4) 보존이 22.6%p 높다(95% CI 17.8~27.4).
- 라벨 노이즈 바닥은 아직 재지 않았다(50개 청취 전). 은폐율 절댓값은 그 값과 함께 읽는다.

### 9-4. 백업

`ckpt_v2/A/best`, `data_v2/testsets`, `results_v2/eval` 의 파일 60개(984MB)를 1660 PC 의 같은 경로에 복사했다. 파일별 SHA-256 이 모두 같다.
새 T2 와 생성 폴더, 기준선 결과(527개, 42MB)도 2026-12-31 에 복사해 해시를 맞췄다. Google 음성은 다시 만들면 달라질 수 있어 이 사본이 필요하다.

---

## 10. B′ 결과 (2026-12-31, RTX 4060 Laptop, 코드 `0b01b26` + 미커밋 수정)

**최종: `ckpt_v2/Bp/step10000` (10,000스텝) + 압축률 폴백.** `model-v2-b-plan.md` §5 의 판정을 모두 통과했다(§10-5).
처음 고른 `ckpt_v2/Bp/best`(5,000스텝)는 T5 babble 에서 미충족이었다(§10-2). 아래는 시간 순서대로 적은 기록이다.

### 10-1. 학습

- 새 `ckpt_v2/A/best` 에서 출발, A 5 : B2 2, λ 0.3, LR 1e-5, 10,000스텝. B2 는 5,591개(`model-v2-synth.md` §9-6).
- 학습 160,000개 = A 114,286(원본 72,986개, 평균 1.6회) + B2 45,714(원본 5,306개, 평균 8.6회). CTC 불가 2개.
- 8.3시간(평가 10회 약 3시간 포함). NaN 0, 할당 재시도 0, 최대 할당 5.50 GiB, 예약 10.18 GiB.
- 첫 시도는 533스텝에서 PC 재부팅으로 끊겨 처음부터 다시 돌렸다(`local-setup.md` §1).
- **best = step 5,000** (B2 검증 디코더 보존율 74.6%, Zeroth CER 0.0088 ≤ 0.0120). `best` 의 가중치가 `checkpoint-5000` 과 같음을 확인했다.

| 스텝 | 1,000 | 2,000 | 3,000 | 4,000 | **5,000** | 6,000 | 7,000 | 8,000 | 9,000 | 10,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zeroth val CER | 0.0125 ✕ | 0.0102 | 0.0097 | 0.0095 | **0.0088** | 0.0084 | 0.0085 | 0.0082 | 0.0070 | 0.0144 ✕ |
| B2 보존 (디코더) | 69.6% | 73.2% | 72.1% | 72.3% | **74.6%** | 74.6% | 73.7% | 74.6% | 74.4% | 73.7% |
| B2 은폐 (디코더) | 6.8% | 4.8% | 5.2% | 6.8% | **5.0%** | 5.7% | 4.8% | 4.8% | 5.2% | 5.0% |
| B2 보존 (CTC) | 72.3% | 75.7% | 78.0% | 79.1% | **79.4%** | 77.8% | 80.0% | 80.7% | 80.5% | 80.9% |

✕ 는 CER 제약(0.0120) 초과. 10,000스텝에서 CER 이 튄 것은 한 발화의 반복 폭주 때문이다(폴백을 쓰면 0.0078, §10-4).

### 10-2. 5,000스텝 평가 (`results_v2/eval/v2bp-20261231`, 폴백 없음)

| 지표 | current | 새 A | **B′** | 새 A CTC | B′ CTC |
|---|---:|---:|---:|---:|---:|
| T2 L2 은폐 | 23.1% | 21.0% | **6.7%** | 4.8% | 3.0% |
| T2 L2 보존 | 38.6% | 39.5% | **65.4%** | 61.2% | 69.7% |
| T2 CER | 0.183 | 0.225 | **0.122** | 0.132 | 0.101 |
| T1 CER | 0.037 | 0.017 | **0.018** | 0.103 | 0.105 |
| T5 JER-L1 noise 10 / 5 / 0 dB | 0.047 / 0.096 / 0.154 | 0.017 / 0.035 / 0.117 | **0.018 / 0.031 / 0.093** | 0.073 / 0.095 / 0.135 | 0.074 / 0.096 / 0.138 |
| T5 JER-L1 babble 10 / 5 / 0 dB | 0.064 / 0.188 / 0.796 | 0.024 / 0.054 / 0.449 | **0.028 / 0.075 / 0.546** | 0.084 / 0.152 / 0.397 | 0.086 / 0.152 / 0.414 |
| noise-only 환각률, 종료 허용(앱) | 0.5% | 0% | **0%** | 0% | 0% |

A·current 의 출력은 이전 두 실행(`v2a-20261230`, `t2-baseline-20261231`)과 모두 같다(공통 11,400개, 차이 0).

**판정 (`model-v2-b-plan.md` §5): T5 babble 한 항목만 미충족, 나머지는 통과.**

| 항목 | 기준 | B′ | 결과 |
|---|---|---|---|
| T2 은폐 | A 21.0%·current 23.1% 보다 낮음 | 6.7% (A 대비 −14.3%p, 95% CI −18.0~−10.9) | 통과 |
| T2 보존 | A 39.5%·current 38.6% 보다 높음 | 65.4% (A 대비 +25.9%p, 95% CI +21.3~+30.2) | 통과 |
| T1 CER | 0.037 이하 필수, 0.022 이내 목표 | 0.018 (A 대비 +0.1%p, 95% CI −0.1~+0.4) | 통과 (목표까지) |
| T5 noise | A 보다 나빠지지 않음 | 세 조건 모두 A 와 구별되지 않음 | 통과 |
| T5 babble | A 보다 나빠지지 않음 | 5 dB 에서 +2.0%p (95% CI +0.1~+4.7). 10·0 dB 도 값은 높으나 CI 가 0 을 포함 | **미충족** |
| noise-only | 종료 허용 기준 기록 | 0% | — |

**읽은 점.**
1. **디코더가 CTC 헤드 수준으로 왔다.** T2 은폐가 21.0% → 6.7% 로, 배우기 전 A 의 CTC 헤드(4.8%)에 가까워졌다.
   유형별로도 자음 36.3 → 9.8%, 모음 29.2 → 7.9%, 탈락·첨가 26.9 → 11.5% 로 모두 줄었다.
   T2 는 B2 와 문장·라벨·TTS 엔진이 다르므로 B2 목소리만 외운 결과로 보이지 않는다.
2. **babble 악화의 가장 큰 원인은 일부 발화의 폭주다.** 출력이 정답의 1.5배를 넘은 발화가 10/5/0 dB 에서 A 0/0/11개, B′ 2/3/23개다(최대 7.9배).
   A 나 B′ 가 폭주한 발화를 빼면 A 0.021/0.053/0.348, B′ 0.017/0.056/0.357 로 비슷하다(사후 분석이라 판정에는 쓰지 않는다).
   다만 폭주만은 아니다. 검증 자료에서는 폭주가 없는 10 dB 에서도 A 보다 0.27%p 나빴다(§10-4).
3. babble 에서도 B′ 는 current 보다 낫다(0.028/0.075/0.546 대 0.064/0.188/0.796).
4. CTC 헤드는 여전히 T1 이 나쁘다(0.105). 앱의 1단계 출력을 바로 대신할 수 없다.

**한계.**
- T2 의 라벨 노이즈 바닥은 아직 재지 않았다(50개 청취 전). 은폐율 절댓값은 그 값과 함께 읽는다.
- T2 는 합성음이다. 실제 청각장애 발화에서 같은 개선이 나온다는 뜻이 아니다(T3·T4 미측정).

### 10-3. 백업

`ckpt_v2/Bp/best`, 학습 메타·로그, B2 전체(5,694개, 1.6GB)와 평가 결과(47개)를 1660 PC 에 복사했다. 해시가 모두 같다.
최종 모델 `ckpt_v2/Bp/step10000` 과 §10-5 의 평가·판정 기록(35개, 932MB), 원본 `checkpoint-10000` 도 복사했고 해시가 같다.

### 10-4. 반복 억제 디코딩 시험 (2026-12-31)

**폭주의 모양.** 대부분 1~19글자가 수십 번 반복된다. 압축비(UTF-8 바이트 ÷ zlib)가 정답은 최대 1.39, 반복 폭주는 대부분 2.5 이상이다.
On-Voice 앱은 온도 폴백 0회, 압축비 임계값 없음이라 막는 장치가 없다(`model-v2-eval.md` §6).

**고르는 자료.** 시험셋으로 고르지 않도록 Zeroth validation 500개 × 소음 시드 2개로 따로 만들었다(babble 10·5·0 dB, noise 0 dB, 깨끗한 음성, B2 검증).
간섭 화자는 T5 와 같은 Zeroth test 풀이다.

| 후보 | 결과 |
|---|---|
| **압축비 2.4 폴백** (넘으면 온도 0.2~1.0, top-k 5 로 다시 생성) | **채택.** 0 dB 두 조건에서 B′ 의 오류가 가장 낮다. 걸리지 않은 출력은 그대로다 |
| 반복 자르기 (3회 이상 이어지면 첫 번째까지) | 폴백보다 조금 못하다 |
| n-gram 금지 (5, 10토큰) | 정상 출력까지 바꾼다. 5토큰은 깨끗한 음성도 나빠진다 |

정상 라벨 78,292개 중 압축비 2.4 를 넘는 것은 1개다.

**시험셋 확인 (B′ 5,000스텝, JER-L1, 폴백 5시드 평균. A·B′ 모두 폴백).** 다시 생성한 발화의 기존 greedy 출력은 모두 재현됐다.

| 조건 | A | B′ | 차이 (95% CI) |
|---|---:|---:|---|
| T1 | 0.013 | 0.013 | +0.03%p (−0.13~+0.20) |
| noise 10 / 5 / 0 dB | 0.017 / 0.029 / 0.067 | 0.018 / 0.031 / 0.071 | +0.07 / +0.18 / +0.41%p (모두 0 포함) |
| babble 10 dB | 0.024 | 0.019 | −0.45%p (−0.94~−0.05) |
| babble 5 dB | 0.054 | 0.060 | +0.57%p (−0.04~+1.20) |
| **babble 0 dB** | 0.363 | 0.381 | **+1.76%p (+0.16~+3.39)** |

T2 은폐·보존은 그대로다(6.7%·65.4%). **babble 0 dB 가 남아 판정은 여전히 미충족이다.**

**10,000스텝 체크포인트 (검증 자료, 폴백, A 대비 JER-L1 차이 %p).** 시험셋 결과는 §10-5 에 있다.

| 조건 | B′ 5,000 (현재 best) | B′ 10,000 |
|---|---|---|
| 깨끗한 음성 | +0.12 (+0.01~+0.24) | +0.01 (−0.10~+0.13) |
| babble 10 dB | +0.27 (+0.12~+0.44) | +0.09 (−0.10~+0.34) |
| babble 5 dB | +0.27 (−0.09~+0.60) | −0.06 (−0.38~+0.24) |
| babble 0 dB | +1.55 (+0.80~+2.27) | +0.23 (−0.53~+0.97) |
| noise 0 dB | +0.26 (−0.07~+0.62) | −0.00 (−0.39~+0.41) |
| B2 검증 보존율 | 74.4% | 73.7% |

- 더 오래 학습한 쪽은 폴백을 쓰면 A 와 구별되지 않고, B2 보존율은 0.7%p 낮다. 폴백이 없으면 폭주는 오히려 더 많다(babble 0 dB 7 → 11개).
- 지금 선택 기준은 보존율만 보고, CER 제약도 greedy 로 잰다. 그래서 10,000스텝은 제약 초과로 빠졌다.
- 그래서 선택 기준을 바꾸고 10,000스텝을 시험셋에서 한 번만 확인하기로 했다(§10-5).

### 10-5. 최종: 10,000스텝 + 폴백 (2026-12-31, `results_v2/eval/v2bp10k-fb-20261231`)

**결과를 본 뒤에 기준을 바꿨다.** 5,000스텝이 시험셋의 babble 에서 떨어진 것을 본 다음의 변경이므로, 처음 계획대로 한 번에 통과한 것과 같지 않다.
- 옛 기준: B2 검증 보존율이 가장 높은 체크포인트. CER 제약은 greedy 로 잰다.
- 새 기준: 폴백을 켜고 잰다. 보존율이 최고값과 1%p 안이면 정상 발화와 소음 성능이 좋은 쪽을 고른다.
- 고를 때는 검증 자료만 봤다(§10-4). 남아 있던 체크포인트는 5,000 과 10,000 둘뿐이라 다른 스텝은 비교하지 못했다.
- 시험셋은 10,000스텝에 한 번만 썼다. 판정 방법(폴백 5시드 평균, 짝지은 부트스트랩)은 돌리기 전에 파일로 고정했다(`judge/PROTOCOL_10k.txt`).
- `train_v2.py` 의 best 선택 코드는 그대로다(옛 기준). 다음 학습 때는 체크포인트를 더 남기고 새 기준으로 고른다.

`step10000` 은 `checkpoint-10000` 을 표준 형식으로 내보낸 것이다(텐서 481개가 모두 같다). `best` 는 덮어쓰지 않았다.

**판정 (`model-v2-b-plan.md` §5): 모두 통과.** A 와 B′ 에 같은 폴백을 썼다.

| 항목 | 기준 | A | **B′ 10,000** | 차이 (95% CI) | 결과 |
|---|---|---:|---:|---|---|
| T2 L2 은폐 | A·current(23.1%)보다 낮음 | 21.0% | **8.8%** | −12.2%p (−15.7~−9.0) | 통과 |
| T2 L2 보존 | A·current(38.6%)보다 높음 | 39.5% | **62.4%** | +22.9%p (+18.4~+27.5) | 통과 |
| T1 CER | 0.037 이하 필수, 0.022 이내 목표 | 0.017 | **0.015** | −0.18%p (−0.35~−0.02) | 통과 (목표까지) |
| T5 noise 10 dB, JER-L1 | A 보다 나빠지지 않음 | 0.017 | **0.016** | −0.15%p (−0.40~+0.07) | 통과 |
| T5 noise 5 dB | 〃 | 0.029 | **0.024** | −0.47%p (−0.81~−0.15) | 통과 |
| T5 noise 0 dB | 〃 | 0.066 | **0.067** | +0.06%p (−0.45~+0.56) | 통과 |
| T5 babble 10 dB | 〃 | 0.024 | **0.020** | −0.40%p (−0.98~+0.19) | 통과 |
| T5 babble 5 dB | 〃 | 0.054 | **0.058** | +0.38%p (−0.23~+1.02) | 통과 |
| T5 babble 0 dB | 〃 | 0.363 | **0.359** | −0.38%p (−2.01~+1.17) | 통과 |
| noise-only 환각률, 종료 허용(앱) | 기록 | 0% | **0%** | — | — |

"나빠지지 않음"은 차이의 95% CI 하한이 0 이하라는 뜻이다. 차이가 없다고 증명한 것은 아니다(babble 5 dB 의 상한은 +1.02%p).
CTC 헤드: T2 은폐 2.8%·보존 69.7%, T2 CER 0.096, T1 CER 0.102. 디코더는 아직 CTC 헤드에 못 미친다.

**읽은 점.**
1. **5,000스텝보다 T2 가 조금 나쁘다.** 은폐 6.7 → 8.8%(+2.1%p, 95% CI +0.5~+3.9), 보존 65.4 → 62.4%(−3.0%p, −5.7~−0.5).
   babble 을 지키는 대신 치른 값이다. B2 검증의 차이(0.7%p)보다 크다.
2. **앱에서 폴백을 켜야 한다.** 다시 푼 발화는 3,600개 중 25개뿐이지만(babble 0 dB 19개), 끄면 babble 0 dB 가 0.359 → 0.527 로 나빠진다(A 는 폴백 없이 0.449).
   설정은 `model-v2-eval.md` §6 에 있다. 다시 푼 결과가 끝까지 기준을 넘은 발화는 없다.
3. **앱의 `suppressBlank: false` 를 유지해야 한다.** 첫 토큰 종료를 막으면 소음만 넣은 200개 모두에서 글자가 나온다(종료 금지 기준 100%).
   허용하면 0% 이고, 첫 토큰이 종료가 아닐 확률은 가장 높은 클립도 0.0009 다.
4. 앱(Core ML 변환, WhisperKit)에서 직접 잰 값은 아직 없다. §10-2 의 한계(T2 라벨 노이즈, 합성음)도 그대로다.

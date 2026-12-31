# model-v2 Phase 4 계획 — B′ 단계 (A 재생 + B2 합성 오발음)

- 작성일: 2026-12-04, 로컬 전환 개정: 2026-12-29
- 상태: **코드(§3), 로컬 환경·데이터, A 재학습 완료(2026-12-30, 결과 `model-v2-train.md` §9).** **새 T2 와 기준선도 끝났다(2026-12-31).** **B2·B′ 도 끝났다(2026-12-31, 결과 `model-v2-train.md` §10): 최종은 10,000스텝 + 압축률 폴백이고 §5 의 판정을 모두 통과했다.** 남은 것은 T2 50개 청취, 앱 폴백 설정과 기기 확인, A-λ0(나중에) 이다.
- 기준: `docs/model-v2-plan.md` §5(B 행), `docs/model-v2-train.md`(옛 A 결과 §8), `docs/model-v2-synth.md`(B2 생성기),
  `docs/local-setup.md`(로컬 환경·데이터)

## 0. 시작 상태

서버를 더 쓸 수 없고 서버의 산출물은 회수하지 못했다.

| 항목 | 상태 |
|---|---|
| A 체크포인트 | **다시 학습했다(2026-12-30).** `ckpt_v2/A/best`, 1660 PC 에 백업. 옛 A 의 결과(T1 CER 0.015, T2 L2 은폐 디코더 21.2%·CTC 4.2%)는 문서에만 남았다 |
| T1, T5 | 다시 만든다. Zeroth 분할과 소음 시드가 고정이라 같은 시험이 되어야 한다(current T1 CER 0.037 로 확인) |
| T2 | **다시 만들었다(2026-12-31).** 401개, `data_v2/testsets/T2.jsonl`, 1660 PC 에 백업(`model-v2-synth.md` §9-5). 라벨 노이즈 청취는 남았다. 옛 T2 수치와 새 T2 수치를 섞어 비교하지 않는다 |
| Zeroth, KsponSpeech, MUSAN, RIR | 다시 받았다(`local-setup.md` §5) |
| 현행 모델 | 저장소에 있음 (`best_model_vocab_e/best`) |
| B1 (AI Hub 71469) | **보류.** B′ 는 B1 없이 진행한다 |

71469 를 다시 시도할 때의 기록: `aihubshell -mode l -datasetkey 71469`. filekey — 라벨 475408·475409·475410·475414·475415·575316
(약 620MB), 발음문항 음원 475406·475407·475412(74GB), 말하기 음원 475404·475405·475411(120GB).
받을 곳은 여유가 약 400GB 인 1660 PC 다. KsponSpeech 원본과 함께 둘 수 있는지 먼저 계산한다.

## 1. 확정한 결정

Q1~Q6 은 2026-12-04 에 확정했다. **개정**은 옛 A 의 값을 기준으로 쓰던 부분만 새 A 의 값으로 바꾼 것이다.

| # | 결정 |
|---|---|
| Q1 | B1 을 기다리지 않고 **B′(A 재생 + B2)** 를 먼저 돌린다 (계획서 절제 "L2 제외"와 같은 구성) |
| Q2 | B2 는 외래어 코퍼스 + **melo 한 목소리**로 시작. B2 validation 만 좋아지고 T2 가 그대로면(과적합 신호) TTS 엔진을 더한다 |
| Q3 | 비율 **A : B2 = 5 : 2** |
| Q4 | best = **B2 validation 의 디코더 보존율**(L2, 높을수록. 2026-12-29 은폐율에서 변경: 엉뚱한 글자로 적어도 은폐율은 낮아진다). 단 Zeroth validation CER 이 A 보다 0.005 넘게 나쁜 체크포인트는 제외. **개정:** 기준값은 새 A 의 `train_v2_meta.json` 에서 읽는다(새 A 0.0070, 옛 A 0.0071). **개정(2026-12-31, 5,000스텝의 시험셋 결과를 본 뒤):** 폴백을 켜고 재고, 보존율이 최고값과 1%p 안이면 정상 발화와 소음 성능이 좋은 쪽을 고른다(`model-v2-train.md` §10-5) |
| Q5 | T1 CER: **current(0.037) 이하 필수**, A + 0.005 이내 목표. **개정:** 새 A 의 T1 CER 로 계산한다(새 A 0.017 → 목표 0.022) |
| Q6 | **A-λ0 대조군**(whisper-small 에서, λ=0, A 와 같은 데이터·예산)을 돌린다 |

## 2. 런 목록 (RTX 4060 Laptop, 순서대로)

| 순서 | 런 | 출발점 | 데이터 | λ | LR | 예산 | 시간(추정) |
|---|---|---|---|---|---|---|---|
| 1 | **A 재학습** | whisper-small | Zeroth + KsponSpeech | 0.3 | 2e-5 | 5에폭 (22,810스텝) | **완료**, 약 14.5시간 |
| 2 | **B′** | 새 `ckpt_v2/A/best` | A 5 : B2 2 | 0.3 | 1e-5 | 10,000스텝 | **완료**, 8.3시간 |
| 3 | **A-λ0** | whisper-small | 1과 같음 | 0 | 2e-5 | 5에폭 | 약 14.5시간 |
| 4 | B′-λ0 (선택) | `ckpt_v2/A/best` | 2와 같음 | 0 | 1e-5 | 10,000스텝 | 5~6시간. A 인코더가 이미 λ=0.3 이라 해석에 한계 |

공통: 배치 8×2, fp16, GC 켬, 증강·확률은 같음(B2 에도 적용), 시드 42.
메모리가 부족하면 배치 4×4 로 바꾸고(유효 배치 16 유지), **비교하는 런 모두에 같은 값**을 쓴다.

## 3. 코드 (완료, 2026-12-29)

| 기능 | 위치 |
|---|---|
| 비율 샘플러: `--mix "A=5,B2=2"`, `--sources "A=…,A=…,B2=…"`. 연속 7개마다 정확히 5:2, 그룹 안 한 바퀴 내 중복 없음 | [v2_mix.py](../v2_mix.py) `mix_schedule` |
| long-form 은 같은 소스끼리만. `finetune_whisper.py` 기본 동작은 그대로 | `SameSourceNeighbors`, `V2Dataset` |
| 검증셋 둘(`--val_jsonl`, `--val_b2_jsonl`): 디코더 CER·JER-L2, CTC JER-L2, B2 의 은폐·보존·오인식률 | `val_metrics`, `HybridTrainer.evaluate` |
| best 선택 `--best_metric eval_select`: 제약 안이면 1 − 보존율, 넘으면 1 + CER(낮을수록 좋음). 조기 종료도 같은 값을 본다 | `select_score` |
| 학습·검증 발화가 겹치면 시작 전에 중단 | [train_v2.py](../train_v2.py) |
| 테스트 | [test_train_v2.py](../test_train_v2.py), [test_whisper_ctc.py](../test_whisper_ctc.py)(배치 안 패딩) |

- 로그 지표 이름: `eval_zeroth_cer_dec`, `eval_zeroth_jer_l2_ctc`, `eval_b2_concealed_dec`, `eval_b2_preserved_ctc`, `eval_select` 등.
  `eval_loss_ce`·`eval_cer` 는 첫 번째 검증셋(Zeroth)의 값이다.
- **옛 A 와 달라진 점.** long-form 같은 소스 제한은 A 재학습에도 적용된다. 옛 A 는 Zeroth 와 KsponSpeech 를 한 클립에 이을 수 있었다.
  A 와 A-λ0 은 같은 코드로 돌리므로 둘의 비교에는 영향이 없다.
- 확인 범위: transformers 4.46.3, 작은 무작위 모델, CPU 에서 A → B′ 전체와 이어 학습을 돌렸다.
  A 단계는 GPU·fp16·실제 데이터로 5에폭과 이어 학습까지 돌렸다(2026-12-30). B′ 도 GPU 로 10,000스텝을 끝까지 돌렸다(2026-12-31).

## 4. 절차 (WSL2, `~/mingly_workspace/Voice-Model-Test-v2`)

### 4-1. 준비

1. `local-setup.md` §3(환경), §4(데이터)
2. T1: `model-v2-eval.md` §7 의 `make_testset_t1.py`
3. current 를 T1 만으로 평가해 CER 0.037 이 다시 나오는지 확인한다. 다르면 학습 전에 원인을 찾는다

### 4-2. A 재학습

명령을 치는 셸마다 아래 네 줄부터 친다.

```bash
Z=$HOME/mingly_workspace/Voice-Model-Test/zeroth_dataset; D=$HOME/mingly_workspace/data
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0
BASE="--require_g2pk --legacy_as_g2p --val_jsonl $Z/validation.jsonl --interferer_jsonl $Z/test.jsonl \
  --noise_root $D/musan/noise --rir_root $D/RIRS_NOISES/simulated_rirs"
SRC_A="--sources $Z=1,data_v2/kspon=1"
```

```bash
python train_v2.py $BASE $SRC_A --dry_run --output_dir ckpt_v2/A          # 데이터·라벨 검사
python train_v2.py $BASE $SRC_A --output_dir ckpt_v2/smoke \
    --max_samples 800 --max_steps 60 --eval_steps 30 --max_val 32 --logging_steps 10     # 배선·메모리·속도
```

배선 점검의 시작·끝 시각과 메모리 줄을 공유한다. 할당 재시도가 0 이고 속도가 추정과 비슷하면 tmux 에서 본 학습을 시작한다.

```bash
python train_v2.py $BASE $SRC_A --output_dir ckpt_v2/A 2>&1 | tee ckpt_v2/A.log
# 끊기면 같은 명령에 --resume_from_checkpoint ckpt_v2/A/checkpoint-<마지막 번호>
```

끝나면 `ckpt_v2/A/best` 를 두 번째 PC 에 복사하고(`local-setup.md` §2) `model-v2-train.md` §5 기준으로 판정한다.

### 4-3. T2 → B2 생성

**T2 를 먼저 만든다**(분리 규칙). T2 에는 Google Cloud TTS 키, B2 에는 melo 가 필요하다(`model-v2-synth.md` §7·§7-1).
합성은 GPU 를 쓰므로 학습과 동시에 돌리지 않는다. A 학습 전에 끝내도 된다.

```bash
python make_synth_mispron.py --require_g2pk --make test --eval_engines gcloud --n_test 0 --review_segmented 0 \
    --lexicon_jsonl $Z/train.jsonl,$Z/test.jsonl --run_name t2_local --install_t2
# data_v2/synth_mispron/t2_local/t2_audit/ 의 50개를 듣고 t2_audit.csv 를 채운 뒤
python t2_audit.py apply --t2 data_v2/testsets/T2.jsonl --sheet data_v2/synth_mispron/t2_local/t2_audit/t2_audit.csv

python make_synth_mispron.py --require_g2pk --make train --t2_manifest data_v2/testsets/T2.jsonl \
    --train_engines melo --n_train 0 --train_variants 10 --lexicon_jsonl $Z/train.jsonl,$Z/test.jsonl \
    --run_name b2_v1 --text_only          # 텍스트를 확인한 뒤 --text_only 를 빼고 --run_name b2_v1_full 로 합성
```

- 실측: T2 401개, B2 5,591개(중복 변형 제거로 추정 7,000개보다 적다. `model-v2-synth.md` §9-6). melo 는 `mingly-melo` 환경에서 돌린다.
- **기준선 재측정.** 새 T2 로 current 와 A(`v2a`, `v2a-ctc`)를 평가한다. 이 값이 §5 의 비교 기준이다.

### 4-4. B′ 학습

```bash
B2=data_v2/synth_mispron/b2_v1_full/B2
SRC_B="--stage Bprime --init_model ckpt_v2/A/best --lr 1e-5 --mix A=5,B2=2 --sources A=$Z,A=data_v2/kspon,B2=$B2 \
  --val_b2_jsonl $B2/validation.jsonl --best_metric eval_select"
python train_v2.py $BASE $SRC_B --max_steps 10000 --dry_run --output_dir ckpt_v2/Bp      # 구성비·교란 자리 수 확인
python train_v2.py $BASE $SRC_B --max_steps 60 --eval_steps 30 --max_val 32 --output_dir ckpt_v2/smoke_b
python train_v2.py $BASE $SRC_B --max_steps 10000 --eval_steps 1000 --output_dir ckpt_v2/Bp 2>&1 | tee ckpt_v2/Bp.log
```

끝에 "CER 제약을 지킨 체크포인트가 하나도 없다"가 나오면 그 best 는 쓰지 않는다.

### 4-5. 평가, 대조군

```bash
CUR=$HOME/mingly_workspace/Voice-Model-Test/best_model_vocab_e/best
python eval_v2.py --run_name v2bp-<날짜> --noise_root $D/musan/noise --noise_only_clips 200 \
    --models current,v2a,v2a-ctc,v2bp,v2bp-ctc --model_path current=$CUR \
    --model_path v2a=ckpt_v2/A/best --model_path v2a-ctc=ctc:ckpt_v2/A/best \
    --model_path v2bp=ckpt_v2/Bp/best --model_path v2bp-ctc=ctc:ckpt_v2/Bp/best
# 최종 모델은 ckpt_v2/Bp/step10000 이고 --fallback 을 붙여 잰다 (새 --run_name)
# A-λ0
python train_v2.py $BASE $SRC_A --stage A-lambda0 --ctc_weight 0 --output_dir ckpt_v2/A_l0 2>&1 | tee ckpt_v2/A_l0.log
```

## 5. 판정 (B′)

T2 의 비교 기준은 **새 T2 에서 다시 잰** current 와 A 의 값이다(2026-12-31, `results_v2/eval/t2-baseline-20261231`).

**B′ 최종(10,000스텝 + 폴백)은 모두 통과했다**(`model-v2-train.md` §10-5). A 와 B′ 는 같은 디코딩으로 비교한다.
"나빠지지 않음"은 발화 단위로 짝지은 부트스트랩에서 차이의 95% CI 하한이 0 이하인 것으로 본다.

| 항목 | 기준 |
|---|---|
| T2 L2 은폐 (디코더) | A(21.0%)·current(23.1%)보다 낮음. 새 라벨 노이즈 바닥과 함께 읽는다 |
| T2 L2 보존 (디코더) | A(39.5%)·current(38.6%)보다 높음 |
| T1 CER | 0.037 이하 필수, 새 A + 0.005 이내 목표 |
| T5 | A 보다 나빠지지 않음 |
| noise-only | 종료 허용(앱) 기준 환각률·앱 노출 기록 (새 A 0%, current 0.5%). 종료 금지(옛 기준) 값은 차선 토큰에 좌우되므로 판정에 쓰지 않는다(`model-v2-train.md` §9-3) |
| CTC 헤드 | 같은 표에 함께 기록. 핵심 질문은 디코더가 CTC 헤드 쪽으로 얼마나 가는가 |

T4(71469 Validation)는 B1 이 없어 판정에서 뺀다.

## 6. 한계

- B2 문장이 적고 목소리가 하나다. T2 개선이 합성음에만 통할 수 있다. 합성음은 청각장애 발화가 아니다.
- B2 에는 실제 사람의 오발음이 없다. B1·C 단계를 대신하지 못한다.
- 새 A 는 옛 A 의 정확한 재현이 아니다(KsponSpeech 부분집합, long-form 규칙, GPU 가 다르다).

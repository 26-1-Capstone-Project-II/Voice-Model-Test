# model-v2 Phase 4 계획 — B′ 단계 (A 재생 + B2 합성 오발음)

- 작성일: 2026-12-04
- 상태: **계획만 확정. 구현·실행 전.**
- 기준: `docs/model-v2-plan.md` §5(B 행), `docs/model-v2-train.md`(A 결과 §8), `docs/model-v2-synth.md`(B2 생성기)

## 0. 시작 상태

| 항목 | 값 |
|---|---|
| 브랜치 / 마지막 학습 코드 | `feat/model-v2` / A 학습·평가는 `a18bea3` |
| A 체크포인트 | 서버 `~/mingly_workspace/Voice-Model-Test-v2/ckpt_v2/A/best` (CTC 헤드 포함) |
| A 결과 | T1 CER 0.015 (current 0.037). T2 L2 은폐: 디코더 21.2%, CTC 헤드 4.2%. 보존: 37.6%, 61.4%. 학습 중 Zeroth validation CER 0.0071 |
| 데이터 | `data_v2/kspon` (51,382개), `data_v2/testsets/{T1,T2}.jsonl`, 서버 `Voice-Model-Test/zeroth_dataset` |
| B1 (AI Hub 71469) | **보류.** 2026-12-04 내려받기 중 서버가 꺼졌다. 원인은 확인하지 않았다. B′ 는 B1 없이 진행한다 |

71469 를 다시 시도할 때의 기록: `aihubshell -mode l -datasetkey 71469`. filekey — 라벨 475408·475409·475410·475414·475415·575316
(약 620MB), 발음문항 음원 475406·475407·475412(74GB), 말하기 음원 475404·475405·475411(120GB).
받을 곳은 `/hdd/mingly_workspace/dataset/71469`(홈 디스크는 여유가 약 200GB). 부분 파일은 확인 없이 지우지 않는다.

## 1. 확정한 결정 (설계안 Q1~Q6, 권장안 채택)

| # | 결정 |
|---|---|
| Q1 | B1 을 기다리지 않고 **B′(A 재생 + B2)** 를 먼저 돌린다 (계획서 절제 "L2 제외"와 같은 구성) |
| Q2 | B2 는 외래어 코퍼스 + **melo 한 목소리**로 시작. B2 validation 만 좋아지고 T2 가 그대로면(과적합 신호) TTS 엔진을 더한다 |
| Q3 | 비율 **A : B2 = 5 : 2** |
| Q4 | best = **B2 validation 의 디코더 은폐율**(L2, 낮을수록). 단 Zeroth validation CER 이 A(0.0071)보다 0.005 넘게 나쁜(> 0.0121) 체크포인트는 제외 |
| Q5 | T1 CER: **current(0.037) 이하 필수**, A(0.015) + 0.005 = **0.020 이내 목표** |
| Q6 | **A-λ0 대조군**(whisper-small 에서, λ=0, A 와 같은 데이터·예산)을 돌린다 |

## 2. 런 목록 (GPU 1장, 순서대로)

| 순서 | 런 | 출발점 | 데이터 | λ | LR | 예산 | 목적 |
|---|---|---|---|---|---|---|---|
| 1 | **B′** | `ckpt_v2/A/best` | A 5 : B2 2 | 0.3 | 1e-5 | 10,000스텝 (약 3시간, 추정) | B 단계 첫 실험 |
| 2 | **A-λ0** | whisper-small | A1+A2 (A 와 동일) | 0 | 2e-5 | 5에폭 (약 7시간) | CTC 가 디코더를 바꿨는지 보는 대조군 |
| 3 | B′-λ0 (선택) | `ckpt_v2/A/best` | B′ 와 동일 | 0 | 1e-5 | 10,000스텝 | 이어 학습에서의 CTC 효과. A 인코더가 이미 λ=0.3 이라 해석에 한계 |

공통: 배치 8×2, fp16, GC 켬, 증강·확률은 A 와 같음(B2 에도 적용), 시드 42.
서버가 꺼진 적이 있으므로 두 GPU 에 동시에 두 런을 걸지 않는다.

## 3. 코드 작업 (이 PC, 순서대로)

1. **비율 샘플러** (`train_v2.py`)
   - `--sources "A=<zeroth>,A=data_v2/kspon,B2=<b2 run>"`, `--mix "A=5,B2=2"`. 비율 샘플링은 `--max_steps` 필수.
     `--mix` 가 없으면 지금의 `경로=배수` 동작 그대로(A-λ0 재현용).
   - 그룹 안 소스는 크기 비례. 그룹 안에서는 한 바퀴를 다 돌기 전에는 중복 없음.
   - 인덱스 생성은 순수 파이썬 모듈(편집 PC 에서 테스트). 실제 구성비를 로그와 `train_v2_meta.json` 에 남긴다.
2. **long-form 은 같은 소스 안에서만** 결합 (TTS 와 실제 발화가 한 클립에 붙지 않게). `finetune_whisper.py` 기본 동작은 그대로.
3. **검증 지표** — 검증셋 둘: Zeroth validation 500 (`g2p`) + B2 validation (`synthetic_asheard`).
   - 셋마다 디코더 CER·JER-L2, CTC greedy JER-L2. B2 셋은 디코더·CTC 의 보존율·은폐율(`v2_metrics.classify_sites`).
   - `load_source` 가 지금은 `canonical` 을 버린다. 레코드에 남겨야 한다.
   - 지표 이름 예: `eval_zeroth_cer_dec`, `eval_zeroth_jer_l2_ctc`, `eval_b2_concealed_dec`.
4. **best 선택** — Q4 규칙. 제약을 넘으면 선택 지표를 큰 값(예: 1 + CER)으로 만들어 뽑히지 않게 한다. 임계값(0.0071, 0.005)은 인자.
   조기 종료도 같은 지표를 본다.
5. **테스트**
   - `label_type` 분기: `g2p` 만 재생성, `synthetic_asheard` 는 `label` 유지, label_type 없으면 중단, kspon 가드
   - CTC 패딩: 배치 안 짧은 샘플의 패딩 프레임(자기 길이 ~ 배치 최대)을 바꿔도 손실 동일 (지금 테스트는 잘리는 구간만 본다)
   - 샘플러: 비율 수렴, 그룹 안 비율, 한 바퀴 내 중복 없음 / long-form 같은 소스
   - 기존 `test_competing_speaker.py`, `test_babble.py` 통과
6. 편집 PC 에는 torch 가 없다. Trainer 를 건드리는 부분은 transformers **4.46.3** 원본과 대조한다.
   A 때의 실패: `remove_unused_columns` 기본값이 collator 앞에서 데이터 키를 지운다(지금은 False).

## 4. 서버 절차

### 4-0. 서버가 꺼진 뒤 상태 확인 (먼저, 출력 공유)

```bash
uptime; last -x | head -5
nvidia-smi
df -h ~ /hdd; free -h
tmux ls
journalctl -b -1 -p err --no-pager 2>/dev/null | tail -30     # 직전 부팅의 오류 (권한 없으면 생략)
cd ~/mingly_workspace/Voice-Model-Test-v2 && git log -1 --oneline
ls -la ckpt_v2/A/best; ls data_v2/kspon data_v2/testsets
du -sh /hdd/mingly_workspace/dataset/71469 2>/dev/null
```

`ckpt_v2/A/best` 나 `data_v2` 가 손상됐으면 학습 전에 멈추고 공유한다.

### 4-1. B2 대량 생성 (코드 작업과 별개로 먼저 가능)

`make_synth_mispron.py` 의 인자는 실행 전에 코드와 대조한다. 초안:

```bash
cd ~/mingly_workspace/Voice-Model-Test-v2 && conda activate mingly
Z=$HOME/mingly_workspace/Voice-Model-Test/zeroth_dataset
PYTHONNOUSERSITE=1 python make_synth_mispron.py --require_g2pk --make train \
    --t2_manifest data_v2/testsets/T2.jsonl --train_engines melo \
    --n_train 0 --train_variants 10 --lexicon_jsonl $Z/train.jsonl,$Z/test.jsonl \
    --run_name b2_v1 --text_only          # 텍스트 단계 확인 후 --text_only 를 빼고 tmux 에서 합성
cat data_v2/synth_mispron/b2_v1/summary.md
```

예상: 약 850문장 × 10변형, 필터 폐기(wiring2 17.5%) 뒤 7,000개 안팎(추정). `review/` 표본 몇 개를 들어 확인한다.

### 4-2. 학습 → 평가

코드가 push 된 뒤: 단위 테스트 → 드라이 런 → 배선 점검(60스텝, 두 검증셋 지표와 best 선택 확인) → B′ 본 학습(tmux) →
`eval_v2.py` 로 `current, v2a, v2a-ctc, v2bp, v2bp-ctc` (`--noise_only_clips 200`).

## 5. 판정 (B′)

| 항목 | 기준 |
|---|---|
| T2 L2 은폐 (디코더) | A(21.2%)·current(23.1%)보다 낮음. 라벨 노이즈 바닥 약 4% 와 함께 읽는다 |
| T2 L2 보존 (디코더) | A(37.6%)·current(38.6%)보다 높음 |
| T1 CER | 0.037 이하 필수, 0.020 이내 목표 |
| T5 | A 보다 나빠지지 않음 |
| noise-only | 환각률·앱 노출 기록 (A: 0%) |
| CTC 헤드 | 같은 표에 함께 기록. 핵심 질문은 디코더가 CTC 헤드(은폐 4.2%) 쪽으로 얼마나 가는가 |

T4(71469 Validation)는 B1 이 없어 판정에서 뺀다.

## 6. 한계

- B2 문장이 적고 목소리가 하나다. T2 개선이 합성음에만 통할 수 있다. 합성음은 청각장애 발화가 아니다.
- B2 에는 실제 사람의 오발음이 없다. B1·C 단계를 대신하지 못한다.

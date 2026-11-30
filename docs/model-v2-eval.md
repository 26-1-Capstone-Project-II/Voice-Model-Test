# model-v2 평가 도구 (Phase 1)

- 작성일: 2026-11-30
- 기준 문서: `docs/model-v2-plan.md` §1(판정 기준)·§2(시험셋)·§3.1(라벨 규약 v2)
- 용도: Phase 1 기준선을 재고, 이후 모든 학습(A·B·C′·C 단계, 설계안 4·5)의 합격 판정에 같은 도구를 쓴다.

| 파일 | 내용 |
|---|---|
| [eval_v2.py](../eval_v2.py) | 매니페스트 → 모델별·시험셋별·조건별 지표, `results_v2/eval/<run_name>/` |
| [v2_metrics.py](../v2_metrics.py) | 지표 계산(순수 파이썬): 두 층 자모 열, 편집 거리, 보존·은폐·오인식, CTC 출력 매핑 |
| [test_v2_metrics.py](../test_v2_metrics.py) | 손으로 만든 예제 단위 테스트 (torch 불필요) |
| [make_testset_t1.py](../make_testset_t1.py) | T1 매니페스트 생성 (Zeroth test + G2P) |

---

## 1. 지표

| 지표 | 정의 | 적용 모델 |
|---|---|---|
| CER | 한글 음절 편집 거리 ÷ 참조 음절 수 | 음절열을 내는 모델 |
| JER-L2 | 초·중·종을 구분한 자모 열의 편집 거리 ÷ 참조 길이 | 음절열을 내는 모델 |
| JER-L1 | 위치 없는 자모 열의 편집 거리 ÷ 참조 길이 | 모든 모델 |
| 보존율·은폐율·오인식률 | §3. 기대 발음(`canonical`)과 정답(`label`)이 다른 자리에서만 | L1: 모든 모델, L2: 음절 모델 |
| 소음 조건 JER | 위 지표를 T5 조건(§4)에서 다시 잼 | 모든 모델 |
| noise-only 환각 | 소음만 8초 넣었을 때 글자를 하나라도 낸 비율(구두점만 낸 클립 제외), 환각 시 avgLogProb, 앱 `confidenceFloor`(−0.8) 대비 마진, 앱 노출(환각이면서 게이트 통과 ÷ 전체). 구 정의(구두점 포함 2글자 이상)도 비교용으로 함께 낸다 | 확신도는 Whisper 만 |

- 오류율은 말뭉치 단위(전체 편집 거리 ÷ 전체 참조 길이)다. 발화 평균은 `results.json` 의 `*_macro`.
- 정규화: NFC 후 한글 음절만 남긴다(공백·구두점·숫자·영문 제거). 버린 양은 요약 표의 "버린 출력/참조" 열.

### 두 층의 자모 열

| 층 | 만드는 법 | '먹어' | '머거' |
|---|---|---|---|
| L2 (초·중·종 구분) | 음절 → 초성·중성·종성. 초성 ㅇ 도 토큰, 종성은 `_` 를 붙여 초성과 구분. 겹받침은 한 토큰 | ㅁ ㅓ _ㄱ ㅇ ㅓ | ㅁ ㅓ ㄱ ㅓ |
| L1 (위치 없는 자모) | 초성 ㅇ 을 빼고, 초성·종성 구분 없이, 겹받침을 두 자음으로 푼다. 모음 일부 병합 | ㅁ ㅓ ㄱ ㅓ | ㅁ ㅓ ㄱ ㅓ |

- **L1 에서는 '먹어'와 '머거'가 같아진다.** 연음·끊어 읽기 차이는 L1 에 나타나지 않는다. 음절 출력 모델은 L2 로 본다.
- L1 모음 병합 기본값 `ㅔ=ㅐ,ㅖ=ㅒ,ㅞ=ㅙ=ㅚ`(앞이 대표, `--l1_merge`). slplab-mfa 의 모음 목록에 이 구분이 없어서
  공통 목록으로 맞춘 것이다. 병합한 모음끼리의 대치는 L1 에서 오류로 세지 않는다.
- `diagnose_farfield_baseline.py` 의 JER 은 초성·종성을 구분하지 않고 초성 ㅇ 을 남기므로 L1·L2 어느 쪽과도 값이 다르다.

---

## 2. 시험셋 매니페스트

경로: `data_v2/testsets/<ID>.jsonl` (gitignore 됨). `eval_v2.py --testsets` 에 적은 ID 마다 이 파일이 있으면
평가하고, 없으면 "건너뜀"으로 적는다. 파일만 만들면 코드를 고치지 않아도 돈다.

| 필드 | 필수 | 쓰임 |
|---|---|---|
| `wav_path` | 예 | 절대 경로 권장. 상대 경로면 매니페스트 파일 위치 기준 |
| `label` | 예 | 정답(들린 대로의 한글 음절열). CER·JER 의 참조 |
| `canonical` | 보존·은폐에 필요 | 기대 발음 = G2P(`transcript`). `label` 과 다른 자리만 보존·은폐 대상 |
| `id` | 권장 | 발화 ID (없으면 `<파일명>:<줄 번호>`). 소음 혼합 시드에 쓰이므로 바꾸지 않는다 |
| `duration` | 권장 | `--max_sec`(30) 초과 발화 제외 |
| `transcript`, `label_type`, `source`, `speaker_id` | 선택 | 라벨 규약 v2. 집계에는 `label_type` 분포만 쓴다 |

- `<ID>.meta.json` 이 있으면 결과에 같이 남는다(G2P 엔진·규약 지문 등).
- 현재 상태: T1 은 `make_testset_t1.py` 로 만든다. T2 는 `make_synth_mispron.py`(`docs/model-v2-synth.md`)가
  만들지만, 평가용 TTS 엔진이 확정되기 전에는 `data_v2/testsets/` 에 설치하지 않는다(생성 폴더를 `--testset_dir` 로 직접 준다).
  T4 는 Phase 2, T3a 는 Phase 5, T3b 는 안심존.
- T3 층화(말명료도·장애 정도별 집계)는 아직 없다. T3a 매니페스트를 만들 때 필드를 정하고 추가한다.

---

## 3. 보존·은폐·오인식 판정

기대 발음 C, 정답 R, 출력 H 를 같은 층(L1 또는 L2)의 토큰열로 바꾼 뒤 **R 을 축으로** 두 번 정렬한다.

1. `align(R, C)` 에서 연속된 불일치 구간 하나를 **자리**로 본다(대치·삽입·삭제가 섞여도 한 자리).
2. 자리의 R 구간에 대응하는 H 구간을 `align(R, H)` 에서 가져온다.
3. H 구간 = R 구간이면 **보존**, = C 구간이면 **은폐**, 둘 다 아니면 **오인식**.
4. 비율 = 해당 판정 자리 수 ÷ 전체 자리 수 (말뭉치 단위).

세부 규칙:

- 두 정렬 모두 R 을 기준열로, 같은 동률 규칙(끝에서 거꾸로, 대각 > 삭제 > 삽입)으로 한다.
  그래서 H = C 이면 모든 자리가 은폐, H = R 이면 모두 보존으로 나온다(같은 토큰이 반복돼 어느 쪽이
  빠졌는지 애매한 경우 포함 — 무작위 열 2만 쌍으로 확인).
- H 구간에는 자리의 R 토큰에 붙은 H 토큰, 자리 안쪽 틈에 끼어든 H 토큰, C 쪽에 삽입이 있던 틈(소리가 빠진
  자리)에 끼어든 H 토큰을 넣는다. 자리 바로 앞뒤에 끼어든 다른 글자는 그 자리 판정에 넣지 않는다(오류율에서 센다).
- H 구간이 빈 채로 보존(빠진 소리를 출력도 뺌)이나 은폐(더해진 소리를 출력이 지움)로 인정하려면 자리 양옆의
  R 토큰이 H 에 남아 있어야 한다. 출력이 통째로 빠진 경우가 보존·은폐로 잡히지 않게 하기 위해서다.
- L1 의 모음 병합으로 C 와 R 이 같아지는 자리(예: ㅐ↔ㅔ)는 L1 에서 자리가 아니다. 연음 차이도 L1 에서는 자리가 아니다.

예시(단위 테스트에 있는 것, 기대 '가치' / 정답 '가티'):

| 출력 | 판정 | 이유 |
|---|---|---|
| 가치 | 은폐 | 틀리게 낸 ㅌ 을 정답 ㅊ 으로 바꿈 |
| 가티 | 보존 | |
| 가피 | 오인식 | |
| 가 | 오인식 | 그 음절이 출력에서 빠짐 |
| (빈 출력) | 오인식 | |
| 아가티 / 아가치 | 보존 / 은폐 | 앞에 낀 음절은 판정에 영향 없음 |
| 가으티 | 보존 | 자리 바로 앞에 낀 음절은 오류율에서 센다 |

소리가 빠지거나 더해진 자리: 기대 '밥' / 정답 '바'에서 출력 '밥' 은폐, '바' 보존, '밤'·빈 출력 오인식.
기대 '가' / 정답 '각'에서 '각' 보존, '가' 은폐, '간'·빈 출력 오인식.

---

## 4. 소음 조건(T5)과 재현성

- `--noisy_testsets`(기본 T1,T3a)의 시험셋에 아래 조건을 더한다. 조건 이름은 `diagnose_farfield_baseline.py` 와 같다.
  - `noise_snr{0,5,10}`: MUSAN noise 를 고정 SNR 로. `diagnose_farfield_baseline.degrade()` → `FarFieldAugmentor._add_noise`.
  - `babble_snr{0,5,10}`: held-out 화자 발화 K=5개를 등파워로 합산해 전 구간에. `diagnose_farfield_baseline.mix_babble()`.
    간섭 풀은 `--interferer_jsonl`(기본 T1 매니페스트 = Zeroth test). MUSAN speech 는 쓰지 않는다.
- 시드: 발화마다 `crc32(시드|시험셋|조건|발화 ID)` 로 `random`·`numpy` 를 다시 맞춘다. 소음 파일 목록은 정렬한다.
  그래서 모델 순서·표본 수(`--num_samples`)·실행 횟수와 상관없이 같은 발화에는 같은 오디오가 들어간다.
- 확인: 같은 설정으로 두 번 돌린 폴더를 `python eval_v2.py --diff_runs A B` 로 비교한다(공통 발화의 출력이 모두 같으면 종료 코드 0).
- MUSAN 이 없으면 소음 조건과 noise-only 는 "실패"로 적는다. 깨끗한 음성으로 대체하지 않는다.
- T1 은 babble 간섭 풀과 같은 집합이다(자기 발화는 뺀다). Zeroth test 를 간섭 풀과 기준선에 함께 쓰는 것은
  `docs/phase0-findings.md` §3 에서 받아들인 이중 사용이다.

---

## 5. 모델 어댑터

| 이름 | 모델 | 출력 | 비고 |
|---|---|---|---|
| `current` | `best_model_vocab_e/best` (whisper-base 전체 미세조정, 런 E) | 음절열 | 서버 v2 worktree 는 LFS 를 받지 않으므로 기존 폴더 경로를 `--model_path` 로 준다. LFS 포인터면 "실패"로 적는다 |
| `whisper-base` | `openai/whisper-base` | 음절열 (정서법) | 참고용. G2P 정답과 표기 규약이 다르다 |
| `whisper-small` | `openai/whisper-small` | 음절열 (정서법) | 참고용, v2 출발점 |
| `slplab-l2` | `slplab/wav2vec2-XLSR-300m_KoreanPhonene_spoken_by_foreigners` @ `8c34079` | 위치 없는 자모 | XLS-R 300M CTC. **AI Hub 71469 로 학습** → T4 에서 유리. **라이선스 표기 없음** → 평가 기준선으로만 쓴다 |
| `slplab-mfa` | `slplab/wav2vec2-xls-r-300m_phone-mfa_korean` @ `e26ff9d` | 위치 없는 음소 기호 | XLS-R 300M CTC, Apache-2.0. 원어민 낭독체 학습 |

- 새 Whisper 체크포인트(v2 A 단계 등): `--models current,v2a --model_path v2a=ckpt_v2/A/best`.
- CTC 디코딩: 프레임 argmax → 반복 축약 → blank(`pad_token_id`) 제거. 단어 경계 `|` 와 특수 토큰은 버린다.
  매핑하지 못한 토큰은 "버린 출력/참조" 열에 나온다.
- slplab-l2 어휘: 호환 자모 45개 + 첫가끝 자모 34개(초성 15·중성 13·종성 6)가 섞여 있다. 첫가끝 자모는 호환 자모로
  바꾸고, 초성 ㅇ(ᄋ)은 버린다(어휘에 없음).
- slplab-mfa 음소 기호 → 자모 매핑(**추정**: 모델 카드의 표가 이미지라 확인하지 못했다. 기호 모양과 7모음 체계로 정함):

  | 기호 | 자모 | 기호 | 자모 | 기호 | 자모 |
  |---|---|---|---|---|---|
  | B / BB / Ph / p | ㅂ / ㅃ / ㅍ / ㅂ(종성) | A / EO / EU | ㅏ / ㅓ / ㅡ | iA / iEO / iO / iU | ㅑ / ㅕ / ㅛ / ㅠ |
  | D / DD / Th / t | ㄷ / ㄸ / ㅌ / ㄷ(종성) | I / O / U | ㅣ / ㅗ / ㅜ | iE | ㅖ (= ㅒ/ㅖ) |
  | G / GG / Kh / k | ㄱ / ㄲ / ㅋ / ㄱ(종성) | E | ㅔ (= ㅐ/ㅔ) | oA / uEO / uI / euI | ㅘ / ㅝ / ㅟ / ㅢ |
  | J / JJ / CHh | ㅈ / ㅉ / ㅊ | M / N / NG | ㅁ / ㄴ / ㅇ(종성) | oE | ㅞ (= ㅙ/ㅞ/ㅚ) |
  | S / SS / H | ㅅ / ㅆ / ㅎ | L / R | ㄹ / ㄹ | | |

  매핑이 틀렸다면 요약의 "L1 오류 상위"에 한 방향으로 쏠린 대치가 크게 나온다. 그때 표를 고친다.

---

## 6. 디코딩 (앱 일치)

Whisper 는 `diagnose_farfield_baseline.GreedyDecoder(neutral=True)` 를 그대로 쓴다. `run_server_pipeline.sh` 의
"앱 일치 디코딩"과 `finetune_whisper.py` 의 생성 설정이 같은 값이다.

- greedy(`num_beams=1`, `do_sample=False`, temperature 0), `language="ko"`, `task="transcribe"`, `max_new_tokens=256`
- `repetition_penalty=1.0`, `no_repeat_ngram_size=0` (앱 WhisperKit 은 HF 반복 억제를 쓰지 않는다)
- `begin_suppress_tokens` 는 모델 설정 그대로(첫 토큰 EOS 금지 유지 — noise-only 환각을 앱과 같게 재현)
- avgLogProb = 생성 토큰 로그확률 평균(앱 `avgLogProb` 대응)

WhisperKit 의 온도 폴백·압축비 검사 같은 앱 쪽 설정은 이 리포에서 확인할 수 없어 반영하지 않았다.

---

## 7. 실행 (학습 서버)

GPU 를 쓰기 전에 `nvidia-smi` 로 다른 학습이 없는지 확인한다. v2 코드는 `~/mingly_workspace/Voice-Model-Test-v2`
(worktree, `docs/model-v2-env.md` §7-2)에서 돌린다.

```bash
cd ~/mingly_workspace/Voice-Model-Test-v2 && conda activate mingly
git pull --ff-only origin feat/model-v2
python test_v2_metrics.py                                    # 단위 테스트

# T1 매니페스트 (한 번만)
PYTHONNOUSERSITE=1 python make_testset_t1.py --require_g2pk \
    --zeroth_dir ~/mingly_workspace/Voice-Model-Test/zeroth_dataset

# 셸 변수는 그 셸에만 있다. tmux 창이든 새 창이든 명령을 치는 셸마다 아래 세 줄부터 다시 친다.
# RUN 은 날짜를 직접 적는다($(date) 를 쓰면 자정을 넘긴 뒤 다른 폴더를 가리킨다).
CUR=$HOME/mingly_workspace/Voice-Model-Test/best_model_vocab_e/best
NOISE=$HOME/mingly_workspace/data/musan/noise
RUN=20261130

# 기준선 (tmux 안에서)
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python eval_v2.py --run_name $RUN \
    --noise_root $NOISE --model_path current=$CUR

# 재현성: 본 실행이 끝난 뒤(nvidia-smi 로 확인) 같은 GPU 에서 일부만 다시 돌려 출력 비교
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python eval_v2.py --run_name ${RUN}-repro \
    --num_samples 40 --noise_only_clips 10 --noise_root $NOISE --model_path current=$CUR
python eval_v2.py --diff_runs results_v2/eval/$RUN results_v2/eval/${RUN}-repro
```

- `--noise_root` 를 빠뜨리면(그리고 `MUSAN_NOISE_DIR` 도 없으면) 소음 조건이 "실패"로 빠진다.
  재현 실행에서 빠지면 `--diff_runs` 는 남은 파일만 비교하므로, 출력의 "A에만 N" 이 0 인지 확인한다.

- 중간에 끊기면 같은 명령에 `--resume` 을 붙인다(끝난 조건 파일은 다시 돌리지 않는다). 설정을 바꿨다면 새 `--run_name`.
- 지표 정의만 바뀌었으면(코드 갱신 후) 같은 명령에 `--resume` 을 붙여 `rows/` 를 다시 집계한다.
  모든 조건 파일이 있으면 모델을 불러오지 않는다. 요약에는 이전 실행 시각·코드가 함께 남는다.
  `--noise_root`·`--model_path` 는 처음 명령과 같게 준다. 빠뜨리면 그 조건이 "실패"로 바뀐다.
- 결과: `results_v2/eval/<run_name>/summary.md`(사람용), `results.json`(전체 집계·환경), `rows/`(발화 단위).
  `rows/` 는 AI Hub 시험셋이 들어간 실행이면 커밋·반출 금지다. 집계 통계도 커밋 전에 사람이 확인한다.

---

## 8. 기준선 (Phase 1)

서버 실행 `results_v2/eval/20261130/summary.md` 에서 옮겼다. 모든 수치는 실제로 돌린 값이다.
T1 은 457발화다.

### 8-1. 실행 조건

| 항목 | 값 |
|---|---|
| 시각 | 2026-11-30 19:35 ~ 20:35 (60분), RTX 3080 1장 |
| 코드 | `7f20b36`. noise-only 표(§8-5)만 `3489da0` 에서 같은 `rows/` 를 다시 집계했다. 요약의 "커밋 안 된 변경 있음"은 `archive/models/finetuned_model_lora/` 의 파일 3개다. 이 파일들은 LFS 속성이 걸린 경로에 LFS 를 거치지 않고 커밋돼 있어서, git 이 포인터로 다시 정리해 비교하면 "수정됨"으로 나온다. 평가 코드는 커밋과 같다 |
| 환경 | torch 2.5.1+cu121, transformers 4.46.3 |
| 설정 | 시드 42, MUSAN noise 930개, babble = T1 457개 풀에서 K=5, L1 병합 `ㅔ=ㅐ,ㅖ=ㅒ,ㅞ=ㅙ=ㅚ`, confidenceFloor −0.8 |
| 모델 | current = 서버 `Voice-Model-Test/best_model_vocab_e/best`, whisper-base `e37978b`, whisper-small `973afd2`, slplab-l2 `8c34079`, slplab-mfa `e26ff9d` |
| 시험셋 | T1 만 평가. T2·T3a·T3b·T4 는 매니페스트가 없어 건너뛰었다 |
| 재현성 | **확인됨.** 같은 코드·같은 GPU 로 다시 돌린 `20261130-repro` 와 비교했다. 재실행은 조건마다 앞 40발화, noise-only 는 10클립만 돌렸다. 5개 모델 × 8개 파일(공통 40, 한쪽에만 0), 공통 1,450발화의 출력이 모두 같았고 avgLogProb 최대 차이는 0 이었다 |

### 8-2. T1 깨끗한 발화

| 모델 | CER | JER-L2 | JER-L1 | 빈 출력 | 버린 출력/참조 |
|---|---:|---:|---:|---:|---:|
| current | 0.037 | 0.025 | 0.024 | 0.0% | 0.000 |
| whisper-base | 0.384 | 0.214 | 0.149 | 0.0% | 0.055 |
| whisper-small | 0.350 | 0.189 | 0.124 | 0.0% | 0.053 |
| slplab-l2 | 해당 없음 | 해당 없음 | 0.499 | 0.0% | 0.000 |
| slplab-mfa | 해당 없음 | 해당 없음 | 0.103 | 0.0% | 0.000 |

### 8-3. T5 (T1 + 소음) — JER-L1, 모든 모델

| 조건 | current | whisper-base | whisper-small | slplab-l2 | slplab-mfa |
|---|---:|---:|---:|---:|---:|
| clean | **0.024** | 0.149 | 0.124 | 0.499 | 0.103 |
| noise_snr10 | **0.047** | 0.196 | 0.140 | 0.553 | 0.173 |
| noise_snr5 | **0.096** | 0.276 | 0.173 | 0.584 | 0.231 |
| noise_snr0 | **0.154** | 0.494 | 0.257 | 0.641 | 0.329 |
| babble_snr10 | **0.064** | 0.240 | 0.157 | 0.595 | 0.340 |
| babble_snr5 | **0.188** | 0.660 | 0.298 | 0.684 | 0.539 |
| babble_snr0 | 0.796 | 1.853 | 1.232 | 0.759 | **0.756** |

### 8-4. T5 — JER-L2 와 CER, 음절을 내는 모델만

| 조건 | JER-L2 current | JER-L2 whisper-base | JER-L2 whisper-small | CER current | CER whisper-base | CER whisper-small |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0.025 | 0.214 | 0.189 | 0.037 | 0.384 | 0.350 |
| noise_snr10 | 0.048 | 0.263 | 0.204 | 0.069 | 0.446 | 0.369 |
| noise_snr5 | 0.097 | 0.339 | 0.235 | 0.127 | 0.521 | 0.402 |
| noise_snr0 | 0.160 | 0.577 | 0.320 | 0.208 | 0.754 | 0.494 |
| babble_snr10 | 0.065 | 0.301 | 0.220 | 0.087 | 0.482 | 0.387 |
| babble_snr5 | 0.198 | 0.745 | 0.366 | 0.251 | 0.938 | 0.547 |
| babble_snr0 | 0.816 | 2.018 | 1.312 | 0.947 | 2.108 | 1.482 |

### 8-5. noise-only 환각과 앱 confidenceFloor (−0.8)

MUSAN 소음만 8초씩 50클립 넣었다. 표의 열은 이렇게 센다.
- **환각:** 글자를 하나라도 낸 클립이다. `.` 처럼 구두점만 낸 클립은 빼고, CTC 모델은 자모 1개 이상이면 센다.
- **마진:** floor − (환각 시 avgLogProb 평균)이다.
- **게이트 통과:** 환각 중 avgLogProb ≥ −0.8 이라 앱이 거르지 못하는 비율이다.
- **앱 노출:** 환각이면서 게이트를 통과한 클립 ÷ 전체 클립이다. 앱 화면에 소음 환각이 뜨는 비율이다.

이 표는 같은 `rows/` 를 `3489da0` 코드에서 `--resume` 으로 다시 집계한 값이다. 재집계 전후로 T1·T5 표가 같은 것을 확인했다.

| 모델 | 환각률 | 환각 시 avgLogProb | 마진 | 게이트 통과 | **앱 노출** | 구 정의: 환각률 · avgLogProb |
|---|---:|---:|---:|---:|---:|---:|
| current | 40.0% (20/50) | −1.539 | 0.739 | 5.0% (1/20) | **2.0% (1/50)** | 6.0% · −0.994 |
| whisper-base | 100.0% | −1.350 | 0.550 | 44.0% | **44.0%** | 80.0% · −0.965 |
| whisper-small | 100.0% | −1.826 | 1.026 | 18.0% | **18.0%** | 84.0% · −1.583 |
| slplab-l2 | 98.0% | 해당 없음(CTC) | — | — | — | 86.0% · — |
| slplab-mfa | 92.0% | 해당 없음(CTC) | — | — | — | 82.0% · — |

자주 나온 출력(클립 수). 입력이 MUSAN 소음이라 AI Hub 데이터와 무관하다.

- current: `.` 30 · `아` 16 · `응.` 2 · `뭐` 1 · `모르게써.` 1
- whisper-base: `아` 9 · `이곳은 이곳은 이곳은 …` 8 · `이 정도는 이 정도의 상태로는 …` 7 · `이 정도는 이 정도는 …` 5
- whisper-small: `아` 7 · `이곳은 이곳에서 가장 큰 기술이 있습…` 6 · `아 아 아 아 …` 5 · `물이 끓여서 물을 끓여줍니다.` 2
- slplab-l2: `ㅏ ㅛ` 5 · `ㅏ` 3 · `ㅏ ㅏ ㅛ` 2 · `ㅣ` 2
- slplab-mfa: `D A` 10 · `A` 5 · (빈 출력) 4 · `A A A A A D A` 2

**구 정의를 바꾼 이유.** 구 정의는 구두점을 포함해 2글자(자모) 이상이고, `diagnose_farfield_baseline.py`·Phase 0 §5 와 같은 기준이다.
이 기준으로는 current 의 `응.` 은 환각, `아` 는 환각이 아니었다. 글자 수가 아니라 마침표 하나가 판정을 가른 셈이다.
Phase 0 기록과 비교할 수 있도록 구 정의 값도 함께 남긴다.

### 8-6. 보존·은폐

T1 에서는 잴 자리가 없다. T1 은 기대 발음과 정답이 모두 G2P(transcript)이기 때문이다.
T2·T3a·T4 매니페스트가 생기면 같은 명령으로 채워진다.

### 8-7. 읽은 점

1. **current 는 babble_snr0 을 뺀 모든 조건에서 가장 낮다.** 0dB babble 에서는 slplab 두 모델(0.756·0.759)이
   current(0.796)보다 조금 낮다. 하지만 셋 다 0.75 를 넘어 쓸 수 있는 수준이 아니다.
2. **Whisper 원본은 참고용이다.** L1 대치 상위는 ㄸ→ㄷ(356·365), ㄷ→ㅆ(355·377), ㅣ→ㅢ(180·207)이다.
   경음화, 종성 표기, '의' 같은 정서법과 G2P 정답의 표기 차이라서, 소리를 잘못 들은 오류와 섞여 있다.
   babble_snr0 에서 JER 이 1 을 넘는다(base 1.853, small 1.232). 삽입이 참조 길이보다 많다는 뜻이다.
   배경 화자의 말까지 받아 적은 것으로 보이나 발화 단위로 확인하지는 않았다.
3. **slplab-mfa 매핑은 그대로 둔다.** L1 대치 상위는 ㅣ→ㅢ 180, ㄸ→ㄷ 154, ㅔ→ㅢ 80 이다.
   - ㅢ: G2P 정답이 '의'를 '이'·'에'로 바꾼 자리에 모델이 `euI` 를 낸 것으로 보인다. 같은 ㅣ→ㅢ 쌍이 정서법으로 적는 Whisper 원본에도 비슷한 규모로 나온다.
   - ㄸ→ㄷ: 경음화 표기 차이다.
   - 이 대치들은 소리 오류가 아니라 라벨 규약 차이다. 세 쌍을 합해도 414개로 참조 43,175토큰의 1.0% 다.
   - 흔한 자모 하나가 통째로 다른 자모로 가는 쏠림(수천 회)은 없었다.
4. **slplab-l2 는 원어민 낭독체에 약하다.** 깨끗한 발화에서도 JER-L1 이 0.499 다.
   - 삭제가 대치보다 많다. 상위 8개 합으로 삭제 3,138, 대치 1,517 이다.
   - 대치는 양방향으로 비슷하다(ㄴ→ㄹ 174, ㄹ→ㄴ 172). 그래서 매핑 쏠림은 아닌 것으로 본다.
   - 외국인 발화(AI Hub 71469)로 학습한 모델이라, 학습 분포와 같은 T4 에서 다시 본다.
5. **current 는 소음 클립의 40% 에 글자를 내지만, 앱 화면에 뜨는 것은 50클립 중 1개(2%)다.**
   - 환각 20개 대부분이 `아` 한 글자이고 확신도가 낮다(평균 −1.539). 그래서 19개는 앱 게이트에 걸린다.
   - 30클립은 `.` 만 냈다. 첫 토큰 EOS 를 막아 두어 빈 출력 대신 마침표를 내는 것으로 보인다.
   - Phase 0 §5 에서 이전 체크포인트(full2)의 구 정의 값은 98% 였다. 당시 출력은 문장 길이의 환각이었다.
     체크포인트가 달라 같은 비교는 아니다. 현행 모델의 소음 환각은 짧아지고 확신도가 낮아졌을 뿐, 사라지지는 않았다.
6. **whisper-small 원본(v2 출발점)은 소음 클립 전부에 글자를 낸다.** 그중 18% 는 앱 게이트를 통과한다.
   - 출력은 같은 구절 반복이나 그럴듯한 문장이다.
   - v2 합격 판정 때는 앱 노출을 current 의 2% 와 비교한다.
7. **50클립은 낮은 비율을 가르기에 거칠다.** 1/50 의 95% 신뢰구간(Clopper-Pearson)은 약 0.05%~10.6% 다.
   - v2 판정에서 앱 노출로 current 와 차이를 말하려면 `--noise_only_clips` 를 늘려야 한다.
   - 클립 시드는 클립 번호로 정해진다. 그래서 늘려도 앞 50개는 이번 실행과 같은 클립이다.

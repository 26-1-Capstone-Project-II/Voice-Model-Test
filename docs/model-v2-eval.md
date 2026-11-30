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
| noise-only 환각 | 소음만 8초 넣었을 때 출력 2글자(자모) 이상인 비율, 환각 시 avgLogProb, 앱 `confidenceFloor`(−0.8) 대비 마진 | 확신도는 Whisper 만 |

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
- 현재 상태: T1 만 만들 수 있다(`make_testset_t1.py`). T2·T4 는 Phase 2, T3a 는 Phase 5, T3b 는 안심존.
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
- 결과: `results_v2/eval/<run_name>/summary.md`(사람용), `results.json`(전체 집계·환경), `rows/`(발화 단위).
  `rows/` 는 AI Hub 시험셋이 들어간 실행이면 커밋·반출 금지다. 집계 통계도 커밋 전에 사람이 확인한다.

---

## 8. 기준선 (Phase 1)

아직 측정 전이다. 서버 실행 결과(`summary.md`)를 받으면 여기에 표를 옮긴다.

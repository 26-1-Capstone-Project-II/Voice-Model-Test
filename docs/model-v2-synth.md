# model-v2 합성 오발음 생성기 (Phase 2 — B2 학습용 · T2 시험용)

- 작성일: 2026-11-30
- 기준 문서: `docs/model-v2-plan.md` §3.2(합성 오발음), §2(분리 규칙), §3.1(라벨 규약 v2)
- 평가 쪽 정의(보존·은폐·L1/L2): `docs/model-v2-eval.md`

| 파일 | 내용 |
|---|---|
| [make_synth_mispron.py](../make_synth_mispron.py) | 생성 파이프라인(서버). 텍스트 단계 → TTS → 인식기 필터 → 분리 규칙 확인 → 매니페스트·확인용 표본·요약 |
| [mispron_synth.py](../mispron_synth.py) | 교란기·기록·G2P 고정점·분리 규칙·인식기 판정·집계 (순수 파이썬) |
| [configs/synth_mispron.json](../configs/synth_mispron.json) | 유형별 확률, 발화당 교란 개수, 규칙표, 필터 기준 |
| [test_mispron_synth.py](../test_mispron_synth.py) | 단위 테스트 (torch 불필요, 편집 PC 에서도 돈다) |
| [loanword_corpus.py](../loanword_corpus.py) | 문장 원천. `generate_sentences(carriers=, with_words=)` 인자를 더했다(기본 출력은 그대로) |

재사용: TTS 백엔드·화자 섭동은 `prepare_loanword_tts.py`, G2P 는 `korean_g2p_nomecab.load_g2p()`(어절 단위),
자모·지표는 `jamo_utils.py`·`v2_metrics.py`, 인식기는 `eval_v2.py` 의 `CTCAdapter`(slplab 모델, 커밋 고정).

---

## 1. 흐름

1. **문장.** `loanword_corpus` 의 carrier 문장이다.
   - 학습(B2)은 `WORDS`, 시험(T2)은 `HELDOUT_WORDS` 로 만든다. 두 어휘는 서로 배타다.
   - carrier 문형도 학습·시험으로 나눈다(§5).
2. **기대 발음.** `canonical = G2P(transcript)` 다. 어절 단위 g2pk 이고, 학습 라벨과 같은 함수다.
   기대 발음 자체가 G2P 고정점이 아니면 그 문장은 뺀다.
3. **교란.** 기대 발음의 자모를 바꾼 글자열이 `label` 이다. 바꾼 자리는 `perturbations` 에 기록한다(§2).
   - 시험: 발화당 1개
   - 학습: 0~3개
4. **텍스트 충실도.** 바꾼 어절에 G2P 를 다시 적용해도 그대로인 글자열만 남긴다(§3-1).
   걸리면 다른 후보로 다시 뽑는다.
5. **합성.** TTS 에 `label` 을 읽힌다. 엔진은 다음과 같이 나눈다.
   - 학습용: `--train_engines`
   - 시험용: `--eval_engines`
   - 학습 쪽에는 화자 섭동(pitch ±2반음, tempo ±10%)을 건다(`--speaker_perturb`).
6. **음성 충실도.** 독립 인식기가 들은 자모와 의도한 글자열을 비교해 버린다(§3-2).
7. **분리 규칙 확인** 뒤 매니페스트를 쓴다. 위반이면 매니페스트를 쓰지 않고 종료 코드 1 로 끝난다.

---

## 2. 교란 유형

| 유형 (`type`) | 하는 일 | 예 | 기본 규칙 (`configs/synth_mispron.json`) |
|---|---|---|---|
| 자음 대치 `consonant_sub` | 초성·종성 자음을 같은 묶음 안의 다른 자음으로 | 가치 → 가티 | 세부 유형 `phonation`(평·경·격), `place`(조음 위치), `manner`(조음 방법). 종성은 대표음 7개 안에서만 |
| 모음 대치 `vowel_sub` | 모음을 이웃 모음으로 | 외출 → 애출 | 이웃표. L1 병합 묶음(ㅐ/ㅔ, ㅒ/ㅖ, ㅙ/ㅞ/ㅚ) 안의 대치는 넣지 않았다(인식기로 검증이 안 되고 현대 서울말에서 구분이 거의 없다) |
| 탈락·첨가 `drop_add` | 초성·종성을 빼거나 더함 | 밥 → 바, 가 → 각 | 세부 유형 `onset_drop`·`coda_drop`·`onset_add`·`coda_add` |
| 끊어 읽기 `segmented` | 어절을 음절마다 따로 합성해 이어 붙임 | 머거써요 → 먹었어요 | **기본 꺼짐**(가중치 0). 확인용 표본만 만든다(§8) |
| 무의미 음절열 `nonsense` | 어절 하나를 같은 음절 수의 무작위 음절열로 | 데시벨 → 껸쬬티 | 어휘 목록의 음절 bigram 이 하나라도 들어가면 버린다 |

**뽑는 순서.** 유형 → 세부 유형 → 자리(초성/종성) → 후보 순으로 고르고, 각 단계는 설정 가중치를 따른다
(처음에는 모두 균등, 계획서 §3.2).

- 혼동 통계를 넣으면 단계 없이 통계의 조건부 확률로 후보를 고른다(§4-2).
- 한 발화 안의 교란끼리는 `min_gap_syllables`(기본 1) 음절 이상 떨어진다.
- 어절 단위 교란(끊어 읽기·무의미)이 걸린 어절에는 다른 교란을 겹치지 않는다.
- 뽑은 유형에 후보가 없거나 후보가 모두 걸리면, 그 자리만 다른 유형으로 다시 뽑는다.
  그래서 실제 유형 분포는 설정과 조금 다를 수 있다. 실제 분포는 요약의 "세부 유형" 줄에 나온다.

**끊어 읽기의 라벨.**
- 라벨은 음절마다 G2P 한 결과를 띄어 쓰지 않고 이은 것이다. 폴백 G2P 로는 `먹었어요` 다.
  g2pk 는 음절 하나만 받으면 받침을 대표음으로 바꿀 것으로 보여 `먹얻어요` 가 될 수 있다(서버 미확인).
  띄어 쓰지 않는 것은 어절 띄어쓰기 규약을 지키기 위해서다.
- 이 라벨은 일부러 G2P 고정점이 아니다. 대신 합성 단위(음절 하나)마다 고정점인지 확인한다.

**무의미 음절열의 '실제 단어' 검사.**
- 어휘 목록에 있는 문장·단어의 모든 음절 bigram 을 모은다. 목록에는 정서법과 발음형(G2P)을 함께 넣는다.
- 무의미 음절열에 그 bigram 이 하나라도 있으면 버린다. 어휘 목록에서 2음절 이상 이어지는 부분 문자열이 나올 수 없게 하는 조건이다.
- 1음절은 대부분 어딘가의 형태소라 막지 않는다.
- 어휘 목록의 기본값은 외래어 코퍼스와 문형뿐이다. 서버에서는 `--lexicon_jsonl` 로 Zeroth 문장을 더한다.
  발음형은 학습용 G2P 캐시(`zeroth_dataset/.g2p_labels_<규약>.json`)를 **읽기만** 하고, 캐시에 없는 문장만 직접 계산한다.

**기록 형식** (`perturbations` 의 원소)

| 필드 | 자모 교란 | 어절 교란(끊어 읽기·무의미) |
|---|---|---|
| `type`, `subtype` | 유형, 세부 유형 | 유형 |
| `eojeol` | 어절 번호(0부터) | 같음 |
| `char`, `syl` | 어절 안 글자 번호, 문장 전체 한글 음절 번호 | 없음 |
| `slot` | `onset`·`vowel`·`coda` | 없음 |
| `from`, `to` | 호환 자모. `""` = 없음(초성 자리면 초성 ㅇ, 종성 자리면 받침 없음) | 어절의 한글 부분(앞뒤 구두점 제외). 음절 수는 같다 |
| `c_syl`, `r_syl` | 바꾸기 전·후 음절 | 없음 |
| `units` | 없음 | 끊어 읽기의 합성 단위 |

`mispron_synth.verify_records()` 는 두 가지를 확인한다. 기록을 기대 발음에 적용하면 라벨이 되는지,
라벨이 기대 발음과 다른 자리가 기록된 자리뿐인지다. 생성 중 모든 발화에 적용하고, 어긋나면 멈춘다.

---

## 3. 충실도 필터

### 3-1. 텍스트 — G2P 고정점

TTS 는 자기 규칙으로 글자를 바꿔 읽는다. 받침 뒤에 모음이 오면 연음한다.
그래서 **G2P 를 다시 적용해도 변하지 않는 글자열만** 합성한다.

- 예: `가아` 에 받침 ㄱ 을 더한 `각아` 는 G2P 가 `가가` 로 바꾸므로 쓰지 않는다. 같은 자리에서 다른 후보를 고른다.
- 판정은 어절 단위다. G2P 가 어절 단위라서다.
- 학습 라벨과 같은 g2pk 를 쓴다. 서버에서는 `--require_g2pk` 로 강제한다. 편집 PC 의 폴백 G2P 는 구개음화·경음화가 빠져 결과가 다르다.

요약 표 1 은 유형별로 시도 수와 걸린 이유(G2P 비고정 / 분리 규칙 / 실제 단어)를 센다.
걸린 시도는 다시 뽑으므로 데이터 손실이 아니라 생성 비용이다. 다만 G2P 비고정 비율이 높은 세부 유형은
그만큼 고를 수 있는 자리가 적다는 뜻이라 유형 분포가 그쪽으로 덜 나온다.

### 3-2. 합성 후 — 독립 인식기

`eval_v2.py` 에 등록된 CTC 자모 모델로 합성음을 듣는다. 비교는 L1(위치 없는 자모, `v2_metrics`)에서 한다.

| 값 | 정의 | 기본 기준 |
|---|---|---|
| 일치도 | 1 − 편집거리(L1(라벨), L1(인식 결과)) ÷ L1(라벨) 길이 | `filter.min_agreement` 0.7 미만이면 버림 |
| 자리 판정 | `v2_metrics.classify_sites(C=기대 발음, R=라벨, H=인식 결과)` — 보존·은폐·오인식 | `filter.drop_concealed` 가 켜져 있으면 은폐 자리가 하나라도 있는 발화를 버림 |

- **은폐로 버리는 이유.** 인식기가 교란 자리를 기대 발음으로 들었다면 TTS 가 오류를 되돌렸을 가능성이 크다.
  그런 발화는 두 경우 모두 해롭다.
  - 학습: 말하지 않은 오류를 적으라고 가르친다(T1 회귀).
  - 시험: 모델이 맞게 들어도 은폐로 잡힌다.
  - 다만 인식기가 기대 발음 쪽으로 고쳐 들은 경우도 섞인다. 확인용 표본의 `_dropped/` 를 들어 구분한다.
- **인식기 선택.** 기본은 `slplab-mfa` 다.
  - Apache-2.0 이고, T1 깨끗한 발화에서 JER-L1 0.103 이다(`docs/model-v2-eval.md` §8).
  - `slplab-l2` 는 T1 에서 0.499 이고 라이선스 표기가 없어, 평가 기준선 외에는 쓰지 않는 쪽을 권한다.
  - `--recognizers slplab-mfa,slplab-l2` 로 둘 다 돌리면 매니페스트에 두 결과가 모두 남는다. 버림은 `--filter_recognizer` 하나로 정한다.
- **필터 모델의 선택 편향.** T2 는 필터 인식기가 크게 틀리거나 은폐한 발화를 빼고 만든다.
  그래서 그 인식기의 T2 수치는 좋게 나오고, 특히 은폐율은 구조상 0 에 가깝다.
  - `T2.meta.json` 의 `recognizer` 에 필터 모델이 남는다.
  - `eval_v2.py` 요약은 그 모델에 †를 붙이고 경고를 적는다. 그 모델의 T2 수치는 비교에서 뺀다.
- **L1 의 한계.** 연음·끊어 읽기 차이와 L1 병합 모음 쌍은 보이지 않는다. 요약에 "L1 검증 불가"로 세고, 사람이 들어 확인한다.
- **필터의 바닥.** 요약 표 2 의 '(오류 없음)' 행은 교란이 없는 학습 발화의 폐기율이다. 인식기 자체의 어긋남으로 버려지는 양이고,
  유형별 폐기율은 이 값과 비교해 읽는다. 기준(0.7)은 이 행의 일치도 분포를 보고 조정한다.

---

## 4. 설정 파일과 혼동 통계

### 4-1. `configs/synth_mispron.json`

| 키 | 뜻 |
|---|---|
| `type_weights` | 유형별 가중치. 기본은 네 유형 1, 끊어 읽기 0 |
| `type_weights_from_stats` | 혼동 통계가 있을 때 자모 유형 3개(자음·모음·탈락첨가)의 비율을 통계로 바꿀지. 세 유형 가중치 합은 설정값을 유지한다 |
| `n_errors.train` / `.test` | 발화당 교란 개수 분포. 시험은 `{"1": 1}` 만 허용한다. 학습은 0개 가중치가 반드시 있어야 한다(없으면 설정 오류) |
| `min_gap_syllables`, `max_tries_per_error` | 교란 간 최소 간격, 교란 하나를 심을 때 시도 한도 |
| `consonant_sub` | `subtype_weights`, `slot_weights`, 초성·종성 묶음표 |
| `vowel_sub.neighbors` | 모음 이웃표 |
| `drop_add` | 세부 유형 가중치, 첨가할 초성·종성 목록 |
| `segmented` | 음절 사이 무음 `gap_ms`, 끊은 어절 앞뒤 무음 `join_gap_ms`, 무음 다듬기 `trim_top_db` |
| `nonsense` | 음절 수 범위, 초성·모음·종성 목록, 받침 확률, 시도 한도 |
| `filter` | `min_agreement`, `drop_concealed`, `l1_merge`. CLI `--min_agreement`, `--drop_concealed on/off` 로 덮어쓴다 |
| `confusion_stats` | 혼동 통계 경로(또는 null). CLI `--confusion_stats` 가 우선 |

설정의 사본과 sha 는 실행마다 `meta.json`·`summary.md` 에 남는다.

### 4-2. 혼동 통계 JSON (`mispron_confusion_v1`)

B1(71469) 전처리, 이후 C2 에서 나올 "기대 자모 → 실제 자모" 통계를 넣는 형식이다. 행은 기대 자모, 열은 실제 자모, 값은 횟수다.

```json
{
  "format": "mispron_confusion_v1",
  "source": "AI Hub 71469 Training 발음문항 (전처리 커밋 xxxxxxx)",
  "onset": {"ㅊ": {"ㅊ": 950, "ㅌ": 30, "ㅈ": 20}, "": {"": 5000, "ㄴ": 3}},
  "vowel": {"ㅚ": {"ㅚ": 80, "ㅐ": 15, "ㅔ": 5}},
  "coda":  {"ㅂ": {"ㅂ": 400, "": 40}, "": {"": 9000, "ㅇ": 12}}
}
```

- `""` 는 없음이다. 초성 자리면 초성 ㅇ(키로 `"ㅇ"` 를 써도 `""` 로 읽는다), 종성 자리면 받침 없음이다.
  - `"ㅂ": {"": 40}` 은 종성 ㅂ 탈락이다.
  - `"": {"ㅇ": 12}` 는 받침 ㅇ 첨가다.
- **대각(맞게 낸 횟수)을 넣는다.** 후보 가중치는 P(실제 | 기대) = 횟수 ÷ 행 합계다. 대각이 없으면 행마다 오류 총량이 같은 것으로 취급된다.
- 자리 고르기: 문장의 각 자리(기대 자모 X)마다 가능한 모든 Y≠X 를 후보로 둔다. 가중치 P(Y|X) 에 비례해 고른다.
  - 규칙표에 없는 대치(예: ㅊ→ㅎ)도 통계에 있으면 나온다.
  - 자음 대치의 세부 유형은 규칙표 묶음으로 사후 분류하고, 어느 묶음에도 없으면 `other` 다.
- 모음 탈락(`""` 열)은 쓰지 않는다.
- **B1 통계는 AI Hub 데이터의 집계다.** `data_v2/` 아래에 두고, 커밋하려면 사람이 먼저 확인한다(CLAUDE.md).

---

## 5. 분리 규칙

| 규칙 | 정의 | 강제 |
|---|---|---|
| 엔진 라이선스 | 학습용은 `mispron_synth.ENGINE_LICENSES` 에서 `train_ok` 인 엔진만. 지금은 `melo`(MIT)뿐이다. `gtts`(약관 없음)·`mms`(CC BY-NC)·`xtts`(비상업)는 학습 지정 시 멈춘다. 등록 안 된 엔진도 멈춘다 | 시작할 때(출력 폴더를 만들기 전), 끝에서 매니페스트 행으로 한 번 더 |
| 엔진 배타 | 학습용과 평가용 엔진 목록이 겹치지 않는다 | 같음 |
| 문장 | 정서법 문장과 라벨(한글만 비교)이 양쪽에 함께 나오지 않는다 | 텍스트 단계에서 빼고, 끝에서 확인 |
| 단어 | 슬롯 단어(`words`)가 겹치지 않는다. 학습은 `WORDS`, 시험은 `HELDOUT_WORDS` | 같음 |
| 교란 어절 | 시험 교란은 **학습 쪽에 나올 수 있는 어절** 밖에만 심는다(아래). 바꾼 결과도 그 밖이어야 한다. 학습 단어(2음절 이상 어절)를 부분 문자열로 품은 어절에도 심지 않는다. 학습 교란의 결과가 시험 교란 어절(기대 발음·라벨 형)이 되면 다시 뽑는다 | 같음 |
| carrier 문형 | 문형 목록을 학습·시험으로 나눈다(`carrier_test_ratio` 0.5, 시드 고정). 같은 문형은 카테고리가 달라도 한쪽에만 간다 | 텍스트 단계 |
| 시험 교란 개수 | T2 행마다 정확히 1개 | 설정 검사와 끝 확인 |

"학습 쪽에 나올 수 있는 어절"은 실제로 뽑힌 학습 문장만이 아니다. `WORDS` × 학습 문형 전부로 만들 수 있는 모든 문장의 어절이고,
정서법과 발음형을 다 넣는다. 그래서 같은 문형 분할로 B2 를 더 크게 다시 만들어도 T2 와 겹치지 않는다.

**B2 만 다시 만들 때** (엔진을 정한 뒤 대량 생성):
- `--make train --t2_manifest <T2.jsonl>` 로 기존 T2 를 기준으로 삼는다.
- T2 의 `T2.meta.json` 에 남은 문형 분할을 그대로 쓴다.
- T2 의 문장·단어·교란 어절과 겹치는 학습 문장은 뺀다.
- T2 엔진과 같은 학습 엔진은 거부한다.
- T2 없이 B2 만 만들려 하면 멈춘다(계획서 §2: 시험셋을 먼저 만든다).

**이 규칙이 보지 않는 것.**
- 조사·어미·문형 속 형태소는 양쪽에 함께 나올 수 있다. 예: 학습 `얘기가` 와 시험 교란 어절 `얘기까지` 는 다른 어절이다.
  단위가 어절이기 때문이다. 시험 교란을 외래어에만 심지 않고 흔한 말에도 심어야, 언어 모델 쪽 끌림(은폐)이 큰 자리를 잴 수 있다.
- A 단계 데이터(Zeroth·KsponSpeech 낭독·대화)와의 어휘 배타는 보지 않는다. 일상어는 어디에나 나온다.

---

## 6. 매니페스트 (라벨 규약 v2)

| 필드 | 값 |
|---|---|
| `id` | `t2_<문장번호>` / `b2_<문장번호>_<변형>` |
| `wav_path`, `duration` | 절대 경로, 초 |
| `transcript` | 정서법 문장 |
| `canonical` | 기대 발음 = G2P(`transcript`) — 교란 전 |
| `label` | 의도한 글자열(심은 오류 포함) = 들린 대로 정답 |
| `label_type` | `synthetic_asheard` |
| `source`, `speaker_id` | `synth_mispron`, `tts:<엔진>` |
| `tts_engine`, `n_errors`, `perturbations`, `words` | 엔진, 교란 개수, 기록(§2), 슬롯 단어 |
| `tts_units`, `tts_gaps_ms`, `speaker_perturb` | 합성 단위(끊어 읽기면 여러 개), 이음 무음, 화자 섭동 여부 |
| `recognizer` | 인식기별 일치도·자리 판정·인식 결과(L1) |

- T2 는 `eval_v2.py` 가 그대로 읽는다. 쓰는 필드는 `id`, `wav_path`, `label`, `canonical`, `duration`, `label_type` 이다.
- B2 는 `train.jsonl`·`validation.jsonl` 폴더라 `finetune_whisper.py --extra_json_dirs` 형식과 같다.
  하지만 **`--apply_g2p` 로 읽으면 라벨이 transcript 에서 다시 만들어져 오류가 지워진다.** v2 로더가 `label_type` 으로 분기하기 전에는 학습에 넣지 않는다.

---

## 7. 서버 실행 (배선 확인: 학습용 melo, 평가용 gtts, 각 300문장)

엔진이 확정되지 않은 배선 확인이다. 그래서 T2 를 `data_v2/testsets/` 에 설치하지 않는다(`--install_t2` 를 쓰지 않음).
평가 도구는 `--testset_dir` 로 생성 폴더를 직접 가리킨다.

```bash
# 0) 상태·설치 확인 (출력을 공유)
cd ~/mingly_workspace/Voice-Model-Test-v2 && conda activate mingly
nvidia-smi                                              # 다른 학습이 쓰는 GPU 는 피해서 아래 CUDA_VISIBLE_DEVICES 를 정한다
git pull --ff-only origin feat/model-v2 && git log -1 --oneline
PYTHONNOUSERSITE=1 python test_mispron_synth.py
PYTHONNOUSERSITE=1 python -c "import g2pk; from melo.api import TTS; from gtts import gTTS; print('ok')"

# 1) 텍스트 단계만 (GPU 안 씀, 수십 초~수 분)
Z=$HOME/mingly_workspace/Voice-Model-Test/zeroth_dataset
PYTHONNOUSERSITE=1 python make_synth_mispron.py --text_only --require_g2pk \
    --train_engines melo --eval_engines gtts \
    --lexicon_jsonl $Z/train.jsonl,$Z/test.jsonl --run_name text1
cat data_v2/synth_mispron/text1/summary.md

# 2) 합성까지 (tmux 안에서, 10~30분 예상: gtts 는 문장마다 네트워크 호출)
tmux new -s synth
cd ~/mingly_workspace/Voice-Model-Test-v2 && conda activate mingly
Z=$HOME/mingly_workspace/Voice-Model-Test/zeroth_dataset
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python make_synth_mispron.py --require_g2pk \
    --train_engines melo --eval_engines gtts --n_train 300 --n_test 300 \
    --lexicon_jsonl $Z/train.jsonl,$Z/test.jsonl --run_name wiring1
cat data_v2/synth_mispron/wiring1/summary.md

# 3) T2 가 평가 도구에 들어가는지 (current·slplab-mfa, 깨끗한 조건만)
CUR=$HOME/mingly_workspace/Voice-Model-Test/best_model_vocab_e/best
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python eval_v2.py --run_name synth-wiring1 \
    --testset_dir data_v2/synth_mispron/wiring1 --testsets T2 --noisy_testsets "" \
    --noise_only_clips 0 --models current,slplab-mfa --model_path current=$CUR
cat results_v2/eval/synth-wiring1/summary.md
```

- 셸 변수(`Z`, `CUR`)는 그 셸에만 있다. tmux 창에서는 다시 친다.
- `--run_name` 폴더가 이미 있으면 멈춘다. 다시 돌릴 때는 이름을 바꾼다.
- 분리 규칙 위반이면 매니페스트를 쓰지 않고 종료 코드 1 이다. 요약의 "분리 규칙" 절에 위반 내용이 나온다.
- 확인용 표본을 PC 에서 들으려면 PC 터미널에서 `scp -r <서버>:~/mingly_workspace/Voice-Model-Test-v2/data_v2/synth_mispron/wiring1/review <PC 폴더>` 로 가져온다.
  자체 문장·TTS 합성음이라 AI Hub 데이터가 아니다. 리포 밖 폴더에 두고 커밋하지 않는다.

---

## 8. 확인용 표본 폴더 (`review/`)

| 폴더 | 내용 |
|---|---|
| `<유형>/` | 채택된 교란 1개짜리 발화, 유형별 무작위 `--review_per_type`(10)개. 학습·시험 섞임 |
| `_dropped/<유형>/` | 인식기 필터가 버린 발화 일부(`--review_dropped_per_type` 5). `none` = 오류 없음, `multi` = 여러 유형 |
| `segmented_sample/<엔진>/` | 끊어 읽기 표본(엔진별 `--review_segmented` 10개). 매니페스트에는 없다. 켤지 정하는 데 쓴다 |
| `review.csv` | 파일, 유형, 엔진, **의도한 글자열(라벨)**, 기대 발음, 바뀐 자리, 합성 단위, 인식기 결과, 빈 칸 "들어 보니(O/X)"·"메모" |

들어 보고 채운 `review.csv` 를 공유하면 유형별로 다음을 정한다.
- 필터 기준을 조정할지
- 걸러지지 않는 유형·세부 유형이 있는지
- 끊어 읽기를 켤지

---

## 9. 결과 (배선 확인)

서버 실행 `data_v2/synth_mispron/{text1,wiring1}/summary.md` 에서 옮겼다. 2026-12-01, 코드 `c706748`, g2pk(규약 `397acda17d3b5dfb`),
시드 42, 학습 melo + 화자 섭동, 평가 gtts, 각 300문장. 인식기 slplab-mfa, 일치도 기준 0.70, 은폐 폐기 켬.

**텍스트 단계.** `text1` 과 `wiring1` 의 표 1 이 같다(시드 고정으로 재현).

| 분할 | 유형 | 후보 시도 | G2P 비고정 | 실제 단어(무의미) | 심음 |
|---|---|---:|---:|---:|---:|
| test | 자음 대치 | 88 | 6 (6.8%) | — | 82 |
| test | 모음 대치 | 69 | 0 | — | 69 |
| test | 탈락·첨가 | 96 | 16 (16.7%) | — | 80 |
| test | 무의미 음절열 | 106 | 27 (25.5%) | 10 | 69 |
| train | 자음 대치 | 111 | 12 (10.8%) | — | 99 |
| train | 모음 대치 | 107 | 0 | — | 107 |
| train | 탈락·첨가 | 132 | 19 (14.4%) | — | 113 |
| train | 무의미 음절열 | 131 | 28 (21.4%) | 14 | 89 |

- 시험 300문장은 모두 교란 1개로 계획됐다.
- 학습은 291문장(9개 배치 실패)이고, 교란 0/1/2/3개 = 68/96/83/44 다.
- 무의미 음절열의 어휘 bigram 은 26,212개다(외래어 코퍼스 + Zeroth train·test).

**합성 후 폐기 (유형별).**

| 분할(엔진) | 유형 | 합성 | 일치도 미달 | 은폐 | **폐기율** | 채택 | 일치도 p10 / p50 / p90 |
|---|---|---:|---:|---:|---:|---:|---|
| test (gtts) | 자음 대치 | 82 | 0 | 6 | **7.3%** | 76 | 0.88 / 0.95 / 1.00 |
| test (gtts) | 모음 대치 | 69 | 0 | 4 | **5.8%** | 65 | 0.90 / 0.96 / 1.00 |
| test (gtts) | 탈락·첨가 | 80 | 0 | 10 | **12.5%** | 70 | 0.88 / 0.95 / 1.00 |
| test (gtts) | 무의미 음절열 | 69 | 1 | 0 | **1.4%** | 68 | 0.81 / 0.90 / 0.96 |
| test (gtts) | 전체 | 300 | 1 | 20 | **7.0%** | 279 | 0.86 / 0.94 / 1.00 |
| train (melo + 섭동) | 자음 대치 | 80 | 70 | 15 | **90.0%** | 8 | 0.33 / 0.53 / 0.70 |
| train (melo + 섭동) | 모음 대치 | 91 | 72 | 14 | **83.5%** | 15 | 0.30 / 0.58 / 0.76 |
| train (melo + 섭동) | 탈락·첨가 | 100 | 79 | 24 | **85.0%** | 15 | 0.36 / 0.57 / 0.76 |
| train (melo + 섭동) | 무의미 음절열 | 82 | 76 | 16 | **93.9%** | 5 | 0.30 / 0.52 / 0.67 |
| train (melo + 섭동) | (오류 없음) | 68 | 51 | 0 | **75.0%** | 17 | 0.31 / 0.60 / 0.78 |
| train (melo + 섭동) | 전체 | 291 | 232 | 41 | **83.2%** | 49 | 0.32 / 0.57 / 0.75 |

**읽은 점.**

1. **시험(gtts)은 쓸 만하다.** 폐기율 7.0% 이고, 폐기 21개 중 20개가 은폐다.
   - 교란 1개 발화의 인식기 자리 판정은 보존 76~78%, 은폐 6~13%, 오인식 10~17% 다.
   - 탈락·첨가의 은폐(12.5%)가 가장 높다.
2. **학습(melo + 화자 섭동)은 이대로 못 쓴다.** 교란이 없는 발화도 75% 가 일치도 미달이다(p50 0.60).
   - 시험 쪽은 p50 0.94 다. 교란 유형과 무관하게 학습 쪽 음성 자체를 인식기가 잘 못 듣는다.
   - 원인은 melo 와 화자 섭동(pitch·tempo) 중 어느 쪽인지 아직 가르지 못했다.
   - 이 실행의 B2(49행)는 쓰지 않는다.
3. **현행 모델(current)의 T2 결과.** CER 0.169, JER-L2 0.100, JER-L1 0.092 다(T1 은 0.037 / 0.025 / 0.024).
   보존·은폐 표는 `results_v2/eval/synth-wiring1/summary.md` 를 받으면 옮긴다.
4. **slplab-mfa 의 T2 수치는 비교에서 뺀다.** JER-L1 이 0.064 인데, slplab-mfa 는 T2 를 거른 필터 모델이다(§3-2).

편집 PC 에서 확인한 것: 단위 테스트 34개 통과, 가짜 TTS·인식기로 합성 이후 경로(매니페스트·표본 폴더·요약·B2 만 다시 만들기).

---

## 10. 남은 결정·한계

- **엔진.** 학습용·평가용 TTS 엔진은 미정이다(계획서 §8-4). 지금 조합(melo 학습, gtts 평가)은 배선 확인용이다.
  - melo 를 학습으로 옮기면 기존 외래어 OOD 평가(`loanword_dataset` test, melo)는 평가 맹점이 생긴다(`docs/datasets-and-licenses.md` §3).
  - **T2 평가 엔진은 현행 모델도 학습하지 않은 엔진이어야 한다.** 현행 모델(런 E)은 gtts 외래어 합성음으로 학습했다
    (`docs/datasets-and-licenses.md` D4). 그래서 gtts 로 만든 T2 에서는 current 가 음향 도메인 덕을 본다.
    문형(carrier)도 외래어 학습셋과 같다. current 와 v2 의 T2 비교가 공정하려면 둘 다 학습하지 않은 엔진이 필요하다.
  - 확정되면 다음을 한다.
    - `ENGINE_LICENSES` 에 새 엔진을 등록한다.
    - T2 를 최종 평가 엔진으로 다시 만들어 `--install_t2` 로 설치한다.
    - 그 T2 를 기준으로 B2 를 대량 생성한다.
- **문장 다양성.** 외래어 코퍼스는 학습 약 850문장(단어당 3문형)이다. 대량 B2 는 `--train_variants` 로 문장당 교란 변형을 늘린다.
  더 다양한 문장이 필요하면 다른 원천(상업 이용 가능한 텍스트)을 더해야 한다.
- **합성음 ≠ 청각장애 발화.** T2 통과는 필요조건일 뿐이다(계획서 §9).
- **인식기 필터의 편향.** `slplab-mfa` 는 원어민 낭독체를 표준 발음 음소로 배운 모델이다. 기대 발음 쪽으로 고쳐 들어
  '은폐'로 버리는 발화가 생길 수 있다. 그러면 T2 가 들리기 쉬운 오류 쪽으로 치우친다. `_dropped/` 청취로 확인한다.

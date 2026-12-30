# python_modeling 폴더 안내

생활습관과 신체 계측만으로, 피검사를 했을 때 이상 소견이 나올 확률을 예측하는 프로젝트다. 데이터는 **국민건강영양조사 9기(2022–2024)**를 쓴다.

**지금 상태 (2026-12-15)** — 모델과 화면이 모두 돌아간다. **https://check-my-health.vercel.app** 에 배포돼 있다. 남은 것은 2024년 test 절반으로 하는 최종 평가다.

| | |
|---|---|
| 대상자 | 만 19세 이상 · 임신 중 아님 · 당뇨 진단 이력 없음 · 공복 8시간 채혈 완료 → **9,256명**, 체질량지수 결측 132명을 빼고 **9,124명** |
| 타겟 | 공복혈당 110 mg/dL 이상 **또는** 당화혈색소 6.1% 이상 → 양성 **1,210명 (13.26%)** |
| 주 모델 | 입력 11개(앱 12칸) 로지스틱. 비교 모델 9개, 기준선 나이+체질량지수 |
| 성적 | 조사구 5겹 교차검증 · AUROC **0.767** · Brier **0.104**. 겹 간 표준편차가 0.0086 이라 셋째 자리 아래는 읽지 않는다 (`eda/04_baseline.ipynb` 셀 9) |
| 배포 | FastAPI + ONNX Runtime. 서버에 sklearn 을 올리지 않는다 |
| 2024년 | 조사구를 층마다 **절반씩 test / 학습**으로 나눴다 (2026-12-15). 학습 절반은 탐색에 쓰기 시작했고, **test 절반은 아직 열지 않았다** → `docs/test_set_policy.md` |

```
python_modeling/
├── README.md       처음 보는 사람에게 쓴 소개
├── index.md        ← 이 문서. 폴더 안을 자세히
├── AGENTS.md       작업 규칙. CLAUDE.md 는 이것을 불러오는 한 줄
├── *.md            현재 쓰는 정리 문서
├── docs/           자료 읽기 노트 · 결정 로그 · 앱 입력 명세 · 그림
├── prep/           데이터 적재 · 입력 변환 · 모델 · 기록 (앱이 쓰는 코드)
├── eda/            노트북과 탐색 스크립트
├── models/         저장된 모델과 메타데이터
├── api/            배포용 FastAPI (api/index.py 가 Vercel 진입점)
├── public/         화면 (index.html 한 장 — 채팅식 설문과 결과)
├── checks/         검산 코드
├── html/           검토·발표용 한 장짜리 정리
├── pyproject.toml  배포 설정 단일 출처 — 진입점·의존성 고정·파이썬 3.12
├── .vercelignore   허용 목록. **원자료가 올라가지 않게 막는다**
├── archive/        지난 단계 문서 (**git 밖**. 이 저장소를 받은 사람에게는 없다)
└── data/           (**git 밖**. 이용 서약상 재배포 불가)
    ├── raw/        원본 데이터 (수정 금지)
    └── interim/    원본에서 뽑은 중간 파일
```

> `archive/` 와 `data/` 는 git 에 올리지 않는다. 그래서 코드나 문서가 `archive/…`
> 를 가리키는 곳은 **저장소를 받은 사람에게는 깨진 참조**다. 예를 들어
> `eda/05_candidates.py` 는 사전 기록을 `archive/모델비교_사전기록_2026-12-12.md`
> 로 가리킨다. 코드와 문서의 `D-0xx` 는 결정 번호이고, 결정 로그도 git 밖에 있다.

## 루트의 md 문서 (현재 기준)

| 파일 | 내용 |
|---|---|
| `prediction_targets.md` | 예측 대상 15개 후보, 판단 기준, 최종 순위 (1위 당뇨 전단계) |
| `knhanes9_data_notes.md` | 국민건강영양조사 9기 검토 요약: 변수, 연도별 차이, 특수 코드, 가중치 |
| `knhanes9_labeled_targets.md` | 9기에서 만들 수 있는 정답(라벨) 목록과 인원수 (초기 집계) |

## docs/ — 자료 읽기 노트와 결정

| 파일 | 내용 |
|---|---|
| `knhanes_guide_notes.md` | 이용지침서를 쪽 번호와 함께 정독한 노트 |
| `knhanes_guide_ch1-2_원문.md` · `knhanes_guide_ch3_원시자료구성_원문.md` · `knhanes_guide_ch4_변수설명서_원문.md` | 이용지침서 I–IV장 원문 정리본 (요약하지 않음) |
| `knhanes_codebook_ch4.csv` | 변수 × 코드값 × 뜻 (전처리 기준) |
| `knhanes_survey_years_ch3.csv` | 항목 × 조사 연도 (1998–2024) |
| `knhanes_csv_만든_이유.md` | md와 csv를 따로 둔 이유와 csv 활용 예시 3가지 |
| `knhanes_확인사항.md` | 원문만으로 확정할 수 없어 따로 확인이 필요한 것 |
| `diabetes_background.md` | 당뇨의 단계·진단기준·검사 지표 정리 (2025 대한당뇨병학회 지침·합의문, Lee 2012 점수), 국가건강검진의 혈당 검사, 타겟 정의 선택지 |
| `prior_prediction_models.md` | **입력 쪽 정리.** 2025 지침 위험인자 10개(원문 확인)와 설문·계측 선행 예측모델 3편의 변수·중요도·성능·한계 |
| `test_set_policy.md` | **2024년 운영 원칙.** 2026-12-15 에 조사구 절반씩 test/학습으로 나누는 설계 변경을 더했다. 나누는 규칙·분할 결과·목록 해시 |
| `eval_plan_dev24.md` | 2024년 학습 절반을 더한 뒤의 평가 계획. **돌리기 전에** 적는다 |
| `data_dictionary.md` · `.csv` · `_codes.csv` | 변수 사전. 연도별 존재 여부·코드·결측 |
| `app_questions.md` | **앱 입력 명세 12칸.** 질문 문구 · 보기 · 건너뛰기 · 모름 처리 · 모델에 들어갈 값 |
| `app_script.md` | **화면 대본.** 말풍선 문구와 흐름. 관문(적용 대상 아님)에서 무엇을 말하는지 |
| `verification_review.md` | 외부 검토에서 나온 지적과 처리 상태 |
| `eda_*.png` | 노트북이 그린 그림 (대상자 흐름 · 입력 분포 · 보정 · 학습 곡선 · 가족력) |

## prep/ — 앱과 모델이 쓰는 코드

| 파일 | 배포 | 내용 |
|---|---|---|
| `features.py` | ○ | 허용 목록 43개 열 → 입력 변수. 금지 열을 읽으면 멈춘다 |
| `model.py` | ○ | **전처리 규칙의 유일한 출처.** 노트북도 여기서 가져다 쓴다. 학습·저장·불러오기. 예측은 `predict()` 로만 |
| `app_input.py` | ○ | **앱의 답을 해석하는 일만.** 보기 → 원자료 코드 · 나이 상한 · 입력 검사. 코드 → 모델 값 변환은 `features.py` 함수를 그대로 부른다 |
| `store.py` | ○ | 답과 결과를 남긴다. **어디에 남기는지는 이 파일만 안다** (Upstash → 파일 → 사실만) |
| `data.py` | ✕ | 원자료 적재와 대상자·타겟 정의. **2022–2023년만 읽는다** (`DEV_YEARS` 검사) |
| `data_dev24.py` | ✕ | 위에 **2024년 학습 절반**을 더해 읽는다. `data.py` 는 그대로 둔다 — 지금 배포된 모델이 어느 자료로 학습됐는지가 흐려지지 않게 |
| `split_hn24.py` | ✕ | 2024년 조사구를 층마다 절반씩 test/학습으로 나눈다. **한 번만 돈다** (결과 파일이 있으면 멈춘다) |

`배포` 칸이 ✕ 인 것은 `.vercelignore` 가 막는다. 원자료를 읽는 코드가 서버에 없으면 읽을 수가 없다.

## eda/ — 노트북과 탐색

| 파일 | 내용 |
|---|---|
| `01_attrition.ipynb` | 전체 → 대상자까지의 인원과 제외 이유, 흐름도 |
| `02_target.ipynb` | 타겟 정의와 양성률 |
| `03_features.ipynb` | 입력 변수가 제대로 만들어졌는지 — 코딩 실수 찾기 |
| `04_baseline.ipynb` | 기준선·비교 모델·주 모델 비교. Brier · 보정 그림 · 구간별 표 |
| `05_candidates.py` | **후보 비교.** 현행(A) 대 스플라인 로지스틱 2 · EBM 6 · XGBoost 12. 교체 조건을 결과 보기 전에 적었고, 불통과 → A 유지 |
| `06_family_history.py` | **탐색.** 가족의 다른 병력 4가지를 더하면? 성능 변화 없음 → 넣지 않는다 |

## models/ — 저장된 모델

| 파일 | 내용 |
|---|---|
| `dm_risk_v1.joblib` | 9,124명 전원으로 학습한 주 모델(전처리 포함 한 덩어리) |
| `dm_risk_v1.onnx` | 배포에 가는 것. sklearn 없이 돈다 |
| `dm_risk_v1.json` | 학습 코드의 내용 해시 · 입력 목록 · 라이브러리 버전 · 자료 없이 되는 검산용 입력 6줄과 기대 확률 |

## checks/ — 검산 코드

| 파일 | 내용 |
|---|---|
| `reproduce_derived.py` | 공개 파생변수 9개(당뇨·고혈압·비만·BMI·콜레스테롤·중성지방·흡연·음주·유산소)를 지침서 SAS로 재현해 0건 차이인지 확인 |
| `check_pdf_text_vs_md.py` | PDF 텍스트 층 ↔ 원문 정리본 md: 쪽마다 빠진 글자가 있는지 |
| `check_codebook_vs_md.py` | 코드북 csv ↔ IV장 md: 변수의 코드·뜻이 양방향으로 일치하는지 |
| `check_data_vs_codebook.py` | 실제 데이터 ↔ 코드북: 지침서에 없는 값이 나오는지, 모든 열이 코드북에 있는지 |
| `build_data_dictionary.py` | 변수 사전을 만들고 같이 검산한다 |
| `extract_hn24_columns.py` | 2024년 파일에서 **열 이름만** 뽑는다. 2024년 경로가 적힌 스크립트를 이 파일로 제한한다 |
| `check_no_leakage.py` | **금지 열이 입력에 들어가지 않는지** |
| `check_model_load.py` | 저장된 모델의 로드 검산이 실제로 막는지 — 확률 틀기·키 지우기·줄 줄이기·**NaN·inf**. `python3 -O` 에서도 같아야 한다 |
| `check_app_path.py` | **앱 경로와 자료 경로가 같은 입력을 만드는지** — 9,124명 전원 대조 |
| `check_drink_recode.py` | 음주 빈도를 실수(주당 일수)로 쓰든 정수(원자료 코드)로 쓰든 모델이 같은지 — D-052 |
| `check_onnx.py` | **커밋된** `.onnx` 가 sklearn 과 같은 확률을 내는지 — D-054 |
| `check_eligibility.py` | **앱의 적용 대상 게이트가 학습 대상자 정의와 같은지** — 원자료 13,194명 양방향 — D-055 |
| `check_api.py` | **API 응답** — 400/422/503 을 가르는지, 적용 대상 아닌 사람에게 확률 칸이 없는지, sklearn 이 안 올라왔는지. **검산이 실제 기록에 시험 줄을 남기지 않는지도 본다** — D-056 |
| `check_event.py` | 화면이 보내는 사건(`/api/event`)을 서버가 거르는지 — 모르는 이름·빠진 자리·남의 자리 값 |
| `check_screen.py` | 화면(`public/index.html`)이 명세와 맞는지 — 질문·관문·결과 카드·눌러서 묻기 |
| `flow.js` | **실제 `index.html` 의 자바스크립트를 꺼내 돌린다.** 브라우저 없이. 사건이 맞는 때에 맞는 이름으로 나가나 |
| `check_bundle.py` | `.vercelignore` 허용 목록이 맞는지 — 보낼 것이 다 가고, **목록에 없는 것이 섞이지 않는지** (양방향) |
| `check_deploy.py` | **배포 번들만으로 도는지** — sklearn·scipy·joblib·data 를 막고 전체 경로를 돌린다. 빌드 때 돈다 — D-058·D-060 |
| `check_photo.py` | 결과지 사진 API — 읽은 글을 값으로 바꾸는 규칙, 여러 장 합치기, 예측. Gemini 는 모의 응답을 쓴다 |
| `make_photo_samples.py` · `make_form_samples.py` | 사진 시험용 가상 결과지. 앞의 것은 단순한 표, 뒤의 것은 **실제 양식의 배치**를 닮게 그린다. 채점은 `eda/16_photo_extract.py` |
| `check_dev24.py` | 2024년 학습 절반을 더한 자료가 **test 절반을 막는지**, 2022–23년과 같은 코드로 들어오는지 |
| `_reverse.py` | 원자료 → 앱 답 역변환. 검산 둘이 함께 쓴다. 실행하지 않는다 |

각 스크립트 맨 위에 "예상 출력"이 적혀 있다. 그 밖의 결과가 나오면 새로 확인할 것.

**코드를 바꾼 뒤 돌릴 것** (2026-12-15 기준 전부 통과):

```
python3 checks/check_no_leakage.py     # 15/15
python3 checks/check_model_load.py     #   8/8
python3 checks/check_app_path.py       # 21/21
python3 checks/check_drink_recode.py   #   8/8
python3 checks/check_onnx.py           #   8/8
python3 checks/check_eligibility.py    #   7/7
python3 checks/check_api.py            # 77/77
python3 checks/check_event.py          # 82/82
python3 checks/check_screen.py         # 54/54
node     checks/flow.js                # 38/38
python3 checks/check_bundle.py         #   8/8
python3 checks/check_deploy.py         # 18/18   (배포 번들만으로 · 빌드 때)
python3 checks/check_dev24.py          #   7/7
python3 prep/app_input.py              # 44/44
```

## html/ — 검토·발표 자료

| 파일 | 내용 |
|---|---|
| `prediction_targets_review.html` | 예측 대상 선정 과정 전체판 |
| `prediction_targets_brief.html` | 위 내용의 요약판 (공유용) |
| `model_candidates_review.html` | 후보 모델 비교 결과 (2022–23년) |
| `dev24_results.html` | 2024년 학습 절반을 더한 비교 결과 |

## archive/ — 지난 단계 (**git 밖**)

이 저장소를 받은 사람에게는 없는 폴더다. 지난 단계 문서와 사전 기록을 둔다.
지금도 유효한 결정은 `decisions_소급기록.md`(D-001~022)와 `decisions.md`(D-023~)에 있고, 나머지는 지금
결정과 다를 수 있다.

드러난 문제와 원인, 그때 내린 판단은 `문제기록.md`(P-001~)에 모은다. 언제 적는지는 `AGENTS.md` 에 있다.

## data/ — 데이터 (**git 밖**)

국민건강영양조사 이용 서약상 재배포할 수 없어 저장소에 넣지 않는다.
[누리집](https://knhanes.kdca.go.kr/)에서 직접 받아 `data/raw/` 에 넣는다.

### raw/ (원본, 손대지 않음)

| 데이터 | 파일 | 용도 |
|---|---|---|
| 국민건강영양조사 9기 | `hn22_all`, `hn23_all`, `hn24_all.sas7bdat` | **학습·시험 (핵심)**. 한 사람이 한 행 |
| | `HN22~24_ALL(SAS).zip` | 위 파일의 원본 압축본 |
| | `HN22~24_24RC(SAS).zip`, `영양조사 코드자료집.xlsx` ×3 | 식단 기록과 음식 코드표. 당뇨 프로젝트에는 쓰지 않음 |
| | `…원시자료 이용지침서.pdf` | 변수 뜻과 코드 확인용 |
| 국민건강보험공단 건강검진 2023 | `nhis_health_checkup_2023.zip` | 외부 검증용 (약 100만 명) |
| 고령화연구패널 (KLoSA) | 없음 (2026-12-08 삭제) | 부모님 돌봄 아이디어용으로 받았으나 보류. 다시 쓰려면 KLoSA 누리집에서 1~10차 SAS와 2024 사망자(Exit) 자료를 다시 받을 것 |

### interim/ (중간 파일)

| 파일 | 내용 |
|---|---|
| `knhanes_guide_pages.txt` | 이용지침서 PDF를 쪽별 텍스트로 뽑은 검색용 파일 |
| `hn2223.parquet` | 2022–23년에서 필요한 열만 뽑아 둔 중간 파일 |
| `hn24_split.csv` | 2024년 조사구 192개의 test/학습 분할 목록. 해시와 개수는 `docs/test_set_policy.md` 에 적어 커밋했다 |
| `hn24_columns.txt` | 2024년 파일의 열 이름만 |

### 기타

- `data/교육부_학생건강검사 표본조사 rawdata_20260429.zip`: 청소년 건강검사 자료. 후보로 검토했지만 사용하지 않음.

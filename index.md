# python_modeling 폴더 안내

생활습관과 신체 계측만으로, 피검사를 했을 때 이상 소견이 나올 확률을 예측하는 프로젝트다. 데이터는 **국민건강영양조사 9기(2022–2024)**를 쓴다.

**지금 상태 (2026-12-11)** — 대상자·타겟·입력·모델이 확정됐고, 앱에 넣을 모델과 입력 변환까지 만들었다. 남은 것은 화면과 2024년 최종 평가다.

| | |
|---|---|
| 대상자 | 만 19세 이상 · 임신 중 아님 · 당뇨 진단 이력 없음 · 공복 8시간 채혈 완료 → **9,256명**, 체질량지수 결측 132명을 빼고 **9,124명** |
| 타겟 | 공복혈당 110 mg/dL 이상 **또는** 당화혈색소 6.1% 이상 → 양성 **1,210명 (13.26%)** |
| 주 모델 | 입력 11개(앱 12칸) 로지스틱. 비교 모델 9개, 기준선 나이+체질량지수 |
| 성적 | 조사구 5겹 교차검증 Brier 0.10409 · AUC 0.7676 |
| 2024년 | **아직 열지 않았다.** 화면까지 만든 뒤 한 번만 쓴다 |

```
python_modeling/
├── index.md        ← 이 문서
├── *.md            현재 쓰는 정리 문서
├── docs/           자료 읽기 노트 · 결정 로그 · 앱 입력 명세
├── prep/           데이터 적재 · 입력 변환 · 모델 (앱이 쓰는 코드)
├── eda/            주피터 노트북 (대상자 흐름 · 타겟 · 기준선 비교)
├── models/         저장된 모델과 메타데이터
├── api/            배포용 FastAPI (api/index.py 가 Vercel 진입점)
├── public/         정적 화면 (지금은 일부러 빈 페이지)
├── pyproject.toml  배포 설정 단일 출처 — 진입점·의존성 고정·파이썬 3.12
├── .vercelignore   허용 목록. **원자료가 올라가지 않게 막는다**
├── checks/         검산 코드
├── html/           최신 발표용 HTML
├── archive/        지난 단계 문서 (참고용)
└── data/
    ├── raw/        원본 데이터 (수정 금지)
    └── interim/    원본에서 뽑은 중간 파일
```

## 루트의 md 문서 (현재 기준)

| 파일 | 내용 |
|---|---|
| `prediction_targets.md` | 예측 대상 15개 후보, 판단 기준, 최종 순위 (1위 당뇨 전단계) |
| `knhanes9_data_notes.md` | 국민건강영양조사 9기 검토 요약: 변수, 연도별 차이, 특수 코드, 가중치 |
| `knhanes9_labeled_targets.md` | 9기에서 만들 수 있는 정답(라벨) 목록과 인원수 (초기 집계) |

## docs/ — 자료 읽기 노트

| 파일 | 내용 |
|---|---|
| `knhanes_guide_notes.md` | 이용지침서를 쪽 번호와 함께 정독한 노트 |
| `knhanes_guide_ch1-2_원문.md` · `knhanes_guide_ch3_원시자료구성_원문.md` · `knhanes_guide_ch4_변수설명서_원문.md` | 이용지침서 I–IV장 원문 정리본 (요약하지 않음) |
| `knhanes_codebook_ch4.csv` | 변수 × 코드값 × 뜻 (전처리 기준) |
| `knhanes_survey_years_ch3.csv` | 항목 × 조사 연도 (1998–2024) |
| `knhanes_csv_만든_이유.md` | md와 csv를 따로 둔 이유와 csv 활용 예시 3가지 |
| `knhanes_확인사항.md` | 원문만으로 확정할 수 없어 따로 확인이 필요한 것 |
| `diabetes_background.md` | 당뇨의 단계·진단기준·검사 지표 정리 (2025 대한당뇨병학회 지침·합의문, Lee 2012 점수), 타겟 정의 선택지 |
| `prior_prediction_models.md` | **입력 쪽 정리.** 2025 지침 위험인자 10개(원문 확인)와 설문·계측 선행 예측모델 3편의 변수·중요도·성능·한계. 후보에 빠진 변수(안정시 심박수·WHtR) 제안 |
| `decisions.md` | **결정 로그.** 문제·선택·근거·버린 안을 번호를 붙여 기록 (D-023~). D-001~022는 `archive/decisions_소급기록.md` |
| `test_set_policy.md` | **2024년 시험 데이터 운영 원칙.** 개발 중 2024년을 읽지 않는 규칙과, 원칙 이전에 2024년에서 본 집계 기록 |
| `data_dictionary.md` · `.csv` | 변수 사전. 연도별 존재 여부·코드·결측 |
| `app_questions.md` | **앱 입력 명세 12칸.** 질문 문구 · 보기 · 건너뛰기 · 모름 처리 · 모델에 들어갈 값. 칸마다 원문 줄 번호와 함수 이름을 출처로 적었다 |

## prep/ — 앱과 모델이 쓰는 코드

| 파일 | 내용 |
|---|---|
| `data.py` | 원자료 적재와 대상자·타겟 정의. **개발 중에는 2022–2023년만 읽는다** (`DEV_YEARS` 검사) |
| `features.py` | 허용 목록 43개 열 → 입력 변수. 금지 열을 읽으면 멈춘다 |
| `model.py` | **전처리 규칙의 유일한 출처.** 노트북도 여기서 가져다 쓴다. 학습·저장·불러오기. 예측은 `predict()` 로만 |
| `app_input.py` | **앱의 답을 해석하는 일만.** 보기 → 원자료 코드 · 나이 상한 · 입력 검사. 코드 → 모델 값 변환은 `features.py` 함수를 그대로 부른다 |

## eda/ — 노트북

| 파일 | 내용 |
|---|---|
| `01_attrition.ipynb` | 전체 → 대상자까지의 인원과 제외 이유, 흐름도 |
| `02_target.ipynb` | 타겟 정의와 양성률 |
| `04_baseline.ipynb` | 기준선·비교 모델·주 모델 비교. Brier · 보정 그림 · 구간별 표 |

## models/ — 저장된 모델

| 파일 | 내용 |
|---|---|
| `dm_risk_v1.joblib` | 9,124명 전원으로 학습한 주 모델(전처리 포함 한 덩어리) |
| `dm_risk_v1.json` | 학습 코드의 내용 해시 · 입력 목록 · 라이브러리 버전 · 자료 없이 되는 검산용 입력 6줄과 기대 확률 |

## checks/ — 검산 코드

| 파일 | 내용 |
|---|---|
| `reproduce_derived.py` | 공개 파생변수 9개(당뇨·고혈압·비만·BMI·콜레스테롤·중성지방·흡연·음주·유산소)를 지침서 SAS로 재현해 0건 차이인지 확인. 결과 해석은 `docs/knhanes_guide_notes.md` 5-3절 |
| `check_pdf_text_vs_md.py` | PDF 텍스트 층 ↔ 원문 정리본 md: 쪽마다 빠진 글자가 있는지 |
| `check_codebook_vs_md.py` | 코드북 csv ↔ IV장 md: 변수의 코드·뜻이 양방향으로 일치하는지 |
| `check_data_vs_codebook.py` | 실제 데이터 ↔ 코드북: 지침서에 없는 값이 나오는지, 모든 열이 코드북에 있는지 |
| `check_no_leakage.py` | **금지 열이 입력에 들어가지 않는지** (12개 검사) |
| `check_model_load.py` | 저장된 모델의 로드 검산이 실제로 막는지 — 확률 틀기·키 지우기·줄 줄이기·**NaN·inf**. `python3 -O` 에서도 같아야 한다 |
| `check_app_path.py` | **앱 경로와 자료 경로가 같은 입력을 만드는지** — 9,124명 전원 대조 + 가족력 손 사례 |
| `check_drink_recode.py` | 음주 빈도를 실수(주당 일수)로 쓰든 정수(원자료 코드)로 쓰든 모델이 같은지 — D-052 |
| `check_onnx.py` | **커밋된** `.onnx` 가 sklearn 과 같은 확률을 내는지, 보기 밖 값에서 여전히 멈추는지 — D-054 |
| `check_eligibility.py` | **앱의 적용 대상 게이트가 학습 대상자 정의와 같은지** — 원자료 13,194명 양방향 — D-055 |
| `_reverse.py` | 원자료 → 앱 답 역변환. 검산 둘이 함께 쓴다. 실행하지 않는다 |
| `check_api.py` | **API 응답** — 400/422/503 을 가르는지, 적용 대상 아닌 사람에게 확률 칸이 없는지, sklearn 이 안 올라왔는지 — D-056 |
| `check_deploy.py` | **배포 번들만으로 도는지 + 원자료가 올라가지 않는지** — sklearn·scipy·joblib·data 를 막고 전체 경로를 돌리고, `.vercelignore` 허용 목록과 의존성 고정을 검사한다. 빌드 때 돈다 — D-058·D-060 |

각 스크립트 맨 위에 "예상 출력"이 적혀 있다. 그 밖의 결과가 나오면 새로 확인할 것.

**코드를 바꾼 뒤 돌릴 것 네 개:**

```
python3 checks/check_no_leakage.py     # 12/12
python3 checks/check_drink_recode.py   # 8/8
python3 checks/check_onnx.py           # 8/8
python3 checks/check_eligibility.py    # 7/7
python3 checks/check_api.py            # 61/61
python3 checks/check_deploy.py         # 10/10 (배포 번들만으로 · 빌드 때)
python3 checks/check_model_load.py     # 5/5
python3 checks/check_app_path.py       # 21/21
python3 prep/app_input.py              # 34/34
```

## html/ — 최신 발표 자료

| 파일 | 내용 |
|---|---|
| `prediction_targets_review.html` | 예측 대상 선정 과정 전체판 |
| `prediction_targets_brief.html` | 위 내용의 요약판 (공유용) |

## archive/ — 지난 단계 (참고만)

| 단계 | 파일 |
|---|---|
| 데이터 찾기 | `public_medical_datasets.html`, `korean_health_data_guide.html` |
| 아이디어 고르기 | `ideation_brief.md`, `health_prediction_ideas.html`, `health_prediction_ideas_top3.html`, `hidden_health_predictor_plan.md` |
| 결정 소급 기록 | `decisions_소급기록.md` (**지금도 유효한 결정이다.** 아래 주의 사항의 예외) |

이 폴더의 내용은 지금 결정과 다를 수 있다 (`decisions_소급기록.md`은 예외 — 현행 결정이다). 예를 들어 `top3.html`은 체성분을 후보로 두고 있지만, 현재는 후보에서 제외했다.

## data/ — 데이터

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

### 기타

- `data/교육부_학생건강검사 표본조사 rawdata_20260429.zip`: 청소년 건강검사 자료. 후보로 검토했지만 사용하지 않음.

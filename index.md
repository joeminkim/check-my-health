# python_modeling 폴더 안내

생활습관과 신체 계측만으로, 피검사를 했을 때 이상 소견이 나올 확률을 예측하는 프로젝트다. 첫 대상은 당뇨 쪽이고 **타겟 정의는 아직 정하는 중**이다(후보는 `docs/diabetes_background.md`). 데이터는 **국민건강영양조사 9기(2022–2024)**를 쓴다.

```
python_modeling/
├── index.md        ← 이 문서
├── *.md            현재 쓰는 정리 문서
├── docs/           자료 읽기 노트
├── checks/         검산 코드 (지침서 내용을 데이터로 재현)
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

## checks/ — 검산 코드

| 파일 | 내용 |
|---|---|
| `reproduce_derived.py` | 공개 파생변수 9개(당뇨·고혈압·비만·BMI·콜레스테롤·중성지방·흡연·음주·유산소)를 지침서 SAS로 재현해 0건 차이인지 확인. 결과 해석은 `docs/knhanes_guide_notes.md` 5-3절 |
| `check_pdf_text_vs_md.py` | PDF 텍스트 층 ↔ 원문 정리본 md: 쪽마다 빠진 글자가 있는지 |
| `check_codebook_vs_md.py` | 코드북 csv ↔ IV장 md: 변수의 코드·뜻이 양방향으로 일치하는지 |
| `check_data_vs_codebook.py` | 실제 데이터 ↔ 코드북: 지침서에 없는 값이 나오는지, 모든 열이 코드북에 있는지 |

각 스크립트 맨 위에 "예상 출력"이 적혀 있다. 그 밖의 결과가 나오면 새로 확인할 것.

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

# 당뇨 위험 예측

국민건강영양조사 자료로 당뇨 위험을 예측하는 Python 머신러닝 프로젝트.

> 이 결과는 진단이 아닙니다. 검사를 받아볼지 정하는 데 참고하는 정보입니다.

## 무엇을 예측하는가

_타겟 정의 중_ (예측 대상, 포함·제외 기준, 입력 변수를 정하는 단계)

배경 정리: [`docs/diabetes_background.md`](docs/diabetes_background.md)

## 데이터

| 데이터 | 용도 |
|---|---|
| 국민건강영양조사 9기 (2022–2024), 질병관리청 | 모델 개발 |
| 국민건강보험공단 건강검진정보 (2023) | 외부 검증 (예정) |

원본 데이터는 이 저장소에 포함하지 않는다. [국민건강영양조사 누리집](https://knhanes.kdca.go.kr/)에서 이용 서약 후 직접 받아 `data/raw/`에 넣는다.

## 진행 상황

- [x] 예측 대상 후보 검토 → [`prediction_targets.md`](prediction_targets.md)
- [x] 데이터 문서 검토 → [`knhanes9_data_notes.md`](knhanes9_data_notes.md)
- [x] 당뇨 정의·검사 지표 조사 → [`docs/diabetes_background.md`](docs/diabetes_background.md)
- [ ] 타겟 정의
- [ ] 데이터 정리
- [ ] 기준선과 모델
- [ ] 평가
- [ ] 웹 서비스 배포

## 결과

_모델 완성 후 작성_

## 폴더 구조

```
├── README.md
├── index.md        폴더별 상세 안내
├── docs/           자료 읽기 노트
├── html/           발표 자료
├── archive/        지난 단계 문서
└── data/           (저장소에 포함하지 않음)
```

## 출처

국민건강영양조사, 2022–2024. 질병관리청.

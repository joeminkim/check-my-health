# 프로젝트 작업 지침

국민건강영양조사 데이터를 열거나 모델을 개발·평가하기 전에 [2024년 테스트 데이터 운영 원칙](docs/test_set_policy.md)을 읽고 따른다.

- 개발 중에는 2022–2023년 자료만 사용한다. 2024년 원자료는 모델과 평가 기준을 확정한 뒤 최종 평가에서만 읽는다.
- 2026-12-15부터 2024년은 조사구 절반씩 test와 학습으로 나뉜다. test 절반은 위 규칙을 그대로 따르고, 학습 절반은 분할 목록이 커밋된 뒤에만 개발에 쓴다. 자세한 규칙은 정책 문서의 "설계 변경" 절을 따른다.
- 2024년에 관해 이미 확인한 집계와 그 사용 범위는 정책 문서의 기록을 따른다.

## 코드를 바꾼 뒤 돌릴 검산

```
python3 checks/check_no_leakage.py     # 12/12
python3 checks/check_model_load.py     # 8/8   (python3 -O 로도 같아야 한다)
python3 checks/check_app_path.py       # 21/21
python3 checks/check_drink_recode.py   # 8/8
python3 checks/check_onnx.py           # 8/8
python3 checks/check_eligibility.py    # 7/7
python3 checks/check_dev24.py          # 7/7   (2024년 학습 절반 · -O 로도 같아야 한다)
python3 checks/check_uric_model.py     # 11/11 (고요산혈증 모델 · -O 로도 같아야 한다)
python3 checks/check_api.py            # 61/61
python3 checks/check_deploy.py         # 10/10 (배포 번들만으로 · 빌드 때)
python3 prep/app_input.py              # 34/34
```

- 숫자나 사실을 보고하기 전에 그 명령을 직접 돌린다. 반올림된 표시값을 기대값으로 쓰지 않는다.
- 노트북 재실행은 stderr를 버리지 않는다. `nbconvert --inplace` 는 실패하면 파일을 쓰지 않아, 오류를 숨기면 **이전 실행의 출력**을 새 결과로 읽게 된다.

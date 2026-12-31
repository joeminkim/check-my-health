# 프로젝트 작업 지침

국민건강영양조사 데이터를 열거나 모델을 개발·평가하기 전에 [2024년 테스트 데이터 운영 원칙](docs/test_set_policy.md)을 읽고 따른다.

- 개발 중에는 2022–2023년 자료만 사용한다. 2024년 원자료는 모델과 평가 기준을 확정한 뒤 최종 평가에서만 읽는다.
- 2026-12-15부터 2024년은 조사구 절반씩 test와 학습으로 나뉜다. test 절반은 위 규칙을 그대로 따르고, 학습 절반은 분할 목록이 커밋된 뒤에만 개발에 쓴다. 자세한 규칙은 정책 문서의 "설계 변경" 절을 따른다.
- 2024년에 관해 이미 확인한 집계와 그 사용 범위는 정책 문서의 기록을 따른다.

## 문제가 드러나면 기록한다 (2026-12-30 정함)

앱이나 분석에서 문제가 드러나면 `archive/문제기록.md` 에 **어떤 문제였고, 무엇이 원인이었고, 어떤 판단을 내렸는지**를 적는다. 쓰는 형식은 그 파일 머리에 있다.

- 고친 작업을 마치기 전에 적는다. 고치지 않기로 했거나 못 고친 것도 적는다.
- `archive/` 는 git 밖이고 본 폴더(`python_modeling`)에만 있다. worktree 에서도 그 파일에 쓴다. 커밋하지 않는다.

## 결정하면 기록한다 (2026-12-31 정함)

사용자가 무엇을 하기로, 하지 않기로, 또는 미루기로 정하면 그날 `archive/decisions.md` 에 **문제, 선택, 근거, 버린 안**을 적는다. 쓰는 형식은 그 파일 머리에 있다.

- 번호는 이어 붙인다(`D-0xx`). 되돌리기 쉬운 것과 답이 하나뿐인 것은 적지 않는다.
- 결정이 바뀌면 옛 항목을 지우지 않고 `뒤집힘 → D-0xx` 로 표시한 뒤 새 항목을 쓴다.
- 이유를 듣지 못했으면 지어내지 않고 "이유 기록 없음" 으로 적는다.
- 결정 내용은 공개하지 않는다. 문제기록과 같이 본 폴더의 `archive/` 에만 두고 커밋하지 않는다.

규칙은 이 파일(`AGENTS.md`)에만 쓴다. `CLAUDE.md` 는 이 파일을 불러오는 한 줄이다.

## 최신 문서와 기록을 구분한다 (2026-12-31 정함)

- **최신 문서**는 지금과 맞게 고쳐 쓴다: README, `index.md`, 이 파일, `docs/test_set_policy.md`, `docs/api_contract_cards.md`, `docs/app_questions.md`, 코드 주석.
- **기록**은 원문을 두고 날짜와 함께 덧붙인다: 평가 계획과 결과, 검토 기록, 분석 노트북, `html/`, `archive/`. 직접 고치는 것은 없는 파일이나 틀린 재현 방법처럼 안내가 잘못됐을 때뿐이다.
- 최신 문서 안의 날짜 붙은 결정과 옛 문장도 기록으로 다룬다.

## 커밋 메시지 (2026-12-19 정함)

`<type>(<scope>): <한글 제목>` — 타입과 범위는 영어, 제목은 한글. 본문은 **0~3줄.**
결과 표·수치는 `docs/` 에, 재는 방법은 코드 머리에, 고민한 과정은 `archive/` 에 둔다.
`archive/` 는 git 밖이므로 커밋에서 가리키지 않는다 — 깨진 참조가 된다.

| 타입 | 쓸 때 |
|---|---|
| `feat` | 기능·자료 경로·모델을 새로 더함 |
| `fix` | 틀린 것을 고침 |
| `eval` | **모델을 재거나 비교함.** 이 프로젝트 전용 타입 — 커밋의 상당수가 평가다 |
| `docs` | 문서만 바뀜 (평가 계획·결정 기록 포함) |
| `refactor` | 동작은 그대로 두고 구조만 바꿈 |
| `chore` | 설정·배포 목록·검산 묶음 |

범위는 대상으로 적는다 — `dm`(당뇨) · `lipid`(이상지질) · `uric`(고요산) · `app` · `deploy`.

- **한 커밋 한 의도.** 성격이 다른 변경을 한 커밋에 담지 않는다.
- 2026-12-19 이전 119개 커밋은 한글 산문 제목이다. 그 뒤부터 이 형식을 쓴다.

## 이름 짓기 (2026-12-30 정함)

파이썬 파일·함수·클래스 이름과 앱 코드(`api/`·`prep/`)의 변수·인자는 영어로 짓는다. 자바스크립트(`public/`·`checks/flow.js`)도 같다. 파이썬 검산(`checks/`)과 한 번 쓰는 스크립트의 변수는 한글이어도 된다. 화면과 서버가 주고받거나 저장하는 항목 이름과 기록용 값(`start`, `blocked` 등)도 영어다(2026-12-31). 옛 경로 `/api/predict`·`/api/healthz` 의 응답 이름은 계약이라 바꾸지 않는다. 주석·화면 문구와 설문 답의 값(`있다`, `월1회` 등)은 한글로 둔다 — 모델 입력 변환이 그 값을 쓴다.

## 앱을 테스트할 때 (2026-12-31 정함)

공개 앱에서 하는 테스트는 실제 사용자 기록과 섞이지 않게 표시한다.

- 화면은 `/?test=1` 로 연다. 브라우저가 기억하며, 위에 "테스트 중" 이 보여야 한다. 끝나면 `/?test=0` 으로 끈다.
- API 로 직접 보낼 때는 `sid` 를 `test-` 로 시작한다.
- 기록은 `test_answers`·`test_events`·`test_suggestions` 에 남고 `python3 view_records.py --test` 로 본다. 결과지 사진과 수치는 테스트여도 저장하지 않는다.

## 코드를 바꾼 뒤 돌릴 검산

```
python3 checks/check_no_leakage.py     # 15/15
python3 checks/check_model_load.py     # 8/8   (python3 -O 로도 같아야 한다)
python3 checks/check_app_path.py       # 21/21
python3 checks/check_drink_recode.py   # 8/8
python3 checks/check_onnx.py           # 8/8
python3 checks/check_eligibility.py    # 7/7
python3 checks/check_dev24.py          # 7/7   (2024년 학습 절반 · -O 로도 같아야 한다)
python3 checks/check_uric_model.py     # 11/11 (고요산혈증 모델 · -O 로도 같아야 한다)
python3 checks/check_api.py            # 79/79
python3 checks/check_screen.py         # 85/85 (화면이 파이썬과 어긋나지 않나)
python3 checks/check_event.py          # 89/89
node    checks/flow.js                 # 88/88 (화면을 실제로 돌려 본다)
python3 checks/check_cards.py          # 98/98 (카드 셋 · /api/cards)
python3 checks/check_deploy.py         # 29/29 (배포 번들만으로 · 빌드 때 · httpx 가 없으면 HTTP 검사를 건너뛰어 수가 준다)
python3 checks/check_photo.py          # 151/151 (결과지 사진 · 모의 Gemini · -O 로도 같아야 한다)
python3 checks/check_bundle.py         # 8/8   (배포에 올라갈 파일 목록)
python3 prep/app_input.py              # 87/87
python3 prep/store.py                  # 20/20 (저장)
```

- 숫자나 사실을 보고하기 전에 그 명령을 직접 돌린다. 반올림된 표시값을 기대값으로 쓰지 않는다.
- 노트북 재실행은 stderr를 버리지 않는다. `nbconvert --inplace` 는 실패하면 파일을 쓰지 않아, 오류를 숨기면 **이전 실행의 출력**을 새 결과로 읽게 된다.

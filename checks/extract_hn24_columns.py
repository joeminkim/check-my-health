"""2024년 파일에서 **열 이름만** 뽑아 data/interim/hn24_columns.txt에 적는다.

왜 따로 뒀나
  2024년 원자료 경로는 정해 둔 스크립트에만 적는다(목록은 docs/test_set_policy.md
  "실수를 막는 방법"). 이 파일은 그중 하나다. 데이터 딕셔너리 생성기는 2024년 파일이 아니라 이 txt를 읽는다.

무엇을 읽지 않나
  pd.read_sas(..., iterator=True)는 SAS7BDATReader를 만들면서 _parse_metadata()로 헤더를
  파싱한다. 반복(next)을 하지 않으므로 **어떤 값도 해독되지 않는다.** 꺼내는 것은 열 이름
  813개와 헤더에 적힌 행 수(6,997)뿐이고, 값·분포·결측 수는 읽지 않는다.

  정확히는: 파일 78.9MB 중 앞 516KB(0.65%, 258KB 페이지 2장)를 읽는다. 두 번째 장은
  page_type 512 = mix page로, 메타데이터와 행 데이터가 섞인 페이지다(이 파일에서는 835행
  분량). 그 바이트가 버퍼에 들어오지만 해독되지 않고 프로그램에 나오지도 않는다.
  "한 줄도 읽지 않는다"가 아니라 "한 값도 해독하지 않는다"가 맞는 표현이다.

  rdr.columns는 pandas 공개 API 문서에 없는 속성이다. 버전이 올라가면 동작이 바뀔 수 있어
  아래 assert(813열·6,997행)를 감지기로 둔다. 실패하면 pandas 구현이 바뀐 것이므로
  pyreadstat(metadataonly=True)으로 바꾸는 것을 검토한다.

근거
  열 이름 목록에는 입력과 정답의 관계도, 결과의 분포도 없다. 반대로 열 구성을 모르고
  설계를 확정하면, 최종 평가에서 "필요한 문항이 없음"을 발견하는 순간 정책 문서의 표에 따라
  설계 변경이 되어 그 모델의 2024년 점수가 탐색 결과로 격하된다. 2026-12-09 사용자 승인.

실행: python_modeling 폴더에서 python checks/extract_hn24_columns.py

2026-12-09 기준 예상 출력: 813개 열, 헤더상 6,997행 (knhanes9_data_notes.md 2절과 같음)
"""
from pathlib import Path

import pandas as pd

SRC = "data/raw/hn24_all.sas7bdat"
OUT = Path("data/interim/hn24_columns.txt")

with pd.read_sas(SRC, format="sas7bdat", iterator=True) as rdr:
    cols = [c.name for c in rdr.columns]   # 값은 읽지 않는다
    nrow = rdr.row_count

OUT.write_text(
    f"# {SRC}의 열 이름만. 생성: checks/extract_hn24_columns.py\n"
    f"# 열 {len(cols)}개, 헤더상 행 {nrow}개. 값·분포는 읽지 않았다\n"
    + "\n".join(cols) + "\n"
)
print(f"열 {len(cols)}개, 헤더상 행 {nrow}개 → {OUT}")
assert len(cols) == 813 and nrow == 6997, (len(cols), nrow)
print("[OK] knhanes9_data_notes.md 2절의 813열·6,997행과 일치")

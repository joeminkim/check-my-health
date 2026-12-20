"""비타민D 부족 후보 — 정답을 만들 수 있나, 필요한 입력이 있나 (2026-12-19).

자료는 2022–2023년뿐이다. 2024년은 열 이름 목록(data/interim/hn24_columns.txt)만 본다.

확인하는 것
  1. 정답 열: 9기에는 HE_VitD 가 없고 HE_D2 · HE_D3 · HE_D3_3epi 로 나뉜다.
     부족 = D2 + D3 < 20 ng/mL. D2 가 검출한계(<0.30) 아래라 빈 사람은 0 으로 둔다.
  2. 계절: 조사 날짜·월 열이 있나. (N_DAY 는 요일이다)
  3. 영양제: LS_1YR(최근 1년 2주 이상 식이보충제) 뿐이고 종류는 모른다.

실행:  python3 eda/08_vitd.py
"""
import re

import pandas as pd

PATHS = {"2022": "data/raw/hn22_all.sas7bdat", "2023": "data/raw/hn23_all.sas7bdat"}
COLS = ["age", "HE_D2", "HE_D2_etc", "HE_D3", "HE_D3_3epi", "LS_1YR"]
DATE_LIKE = re.compile(r"month|mon$|date|season|qtr|week|day", re.I)

hn24_cols = [c for c in open("data/interim/hn24_columns.txt").read().split("\n")
             if c and not c.startswith("#")]
print("2024 열 목록 · 비타민D:", [c for c in hn24_cols if re.match(r"HE_D\d", c)])
print("2024 열 목록 · 날짜 비슷한 열:", [c for c in hn24_cols if DATE_LIKE.search(c)])

for year, path in PATHS.items():
    d = pd.read_sas(path)
    print(f"\n== {year}: 전체 {len(d)}명")
    print("날짜 비슷한 열:", [c for c in d.columns if DATE_LIKE.search(c)])

    d = d[COLS]
    m = d[d.HE_D3.notna()]
    print(f"D3 측정 {len(m)}명, 나이 {m.age.min():.0f}~{m.age.max():.0f}")
    print(f"측정자 중 D2 빔 {m.HE_D2.isna().sum()}명 "
          f"(_etc 값: {m.HE_D2_etc.str.decode('utf-8').value_counts().to_dict()})")

    a = m[m.age >= 19]
    low = (a.HE_D3 + a.HE_D2.fillna(0)) < 20
    print(f"19세 이상 {len(a)}명 · D2+D3 < 20: {low.sum()}명 ({low.mean():.1%})")

    ls = d[d.age >= 19].LS_1YR.value_counts(dropna=False).sort_index()
    print("19세 이상 LS_1YR (1 예 · 2 아니오 · 9 모름):", ls.to_dict())

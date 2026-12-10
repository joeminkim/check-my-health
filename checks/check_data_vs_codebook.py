"""검산: 실제 데이터 ↔ 코드북 csv. 범주형 변수에 지침서에 없는 값이 나오는지, 데이터 열이 모두 코드북에 있는지 본다.
실행: python_modeling 폴더에서 python checks/check_data_vs_codebook.py

읽는 범위: 2022·2023년만 (docs/test_set_policy.md). 2024년을 읽던 줄은 아래에 주석으로 남겨 뒀다.

2026-12-09 기준 예상 출력 (22·23년):
- 데이터 열 723개가 모두 코드북에 있어야 함 ("코드북에 없는 열: []")
- 지침서 코드로 설명 안 되는 값: 9건
  - BM14_1 99 (22·23년 각 70명·145명): 지침서에 없는 코드. docs/knhanes_확인사항.md 4번
  - ainc·ainc_1·BS6_4·EC_wht_23의 88·99·888·999: 특수코드가 아니라 실제 값
    (옆 값 87·89·98도 있다. 같은 판단을 docs/data_dictionary.md 4절 "오탐을 걸러낸 기준"에 코드로 옮겼다)

2024년을 함께 읽던 때의 기록 (원칙 이전):
- 데이터 열은 3년 합집합 948개였고 모두 코드북에 있었다
- BM14_1은 2024년에 99 대신 9를 쓴다 → 연도마다 코드가 다를 수 있다는 유일한 확인된 사례
- BS6_2도 그때 목록에 있었다 (2024년에만 나타남)
"""
import glob, re, sys
import numpy as np, pandas as pd

RAW = "data/raw"

cb = pd.read_csv("docs/knhanes_codebook_ch4.csv", dtype=str, keep_default_na=False)
def expand(v):
    v = v.strip()
    m = re.fullmatch(r"(\w*?)(\d+)\s*~\s*(\w*?)(\d+)", v)
    if m and m.group(1).lower() == m.group(3).lower():
        w = len(m.group(2)); return [f"{m.group(1)}{i:0{w}d}" for i in range(int(m.group(2)), int(m.group(4)) + 1)]
    return [v]
cb["var"] = cb["var"].map(expand); cb = cb.explode("var")
cb["key"] = cb["var"].str.strip().str.lower()

# 2026-12-09: 2024년 시험 데이터 운영 원칙(docs/test_set_policy.md)에 맞춰 22·23년만 읽는다.
# 원래 코드 ↓ 아래 "예상 출력"의 2024년 항목(BM14_1이 2024년에는 9를 씀 등)은 이 줄로 확인한 것이다.
# data = {y: pd.read_sas(f"{RAW}/hn{y}_all.sas7bdat", format="sas7bdat") for y in (22, 23, 24)}
# 최종 평가 때 2024년을 포함해 다시 돌리려면 위 줄을 살리고 아래 줄을 주석 처리한다.
YEARS = (22, 23)
data = {y: pd.read_sas(f"{RAW}/hn{y}_all.sas7bdat", format="sas7bdat") for y in YEARS}
for d in data.values():
    d.columns = [c.lower() for c in d.columns]

def to_num(s):
    try: return float(s.replace(",", ""))
    except ValueError: return None

def explained(v, codes, ranges, has_box):
    if any(abs(v - c) < 1e-9 for c in codes): return True
    if any(lo <= v <= hi for lo, hi in ranges): return True
    return has_box  # 자유 입력(□□) 변수는 범위 밖 숫자도 허용하되 아래에서 따로 보고

rows = []
for key, g in cb.groupby("key"):
    codes, ranges = [], []
    for c in g["code"]:
        c = c.strip()
        m = re.fullmatch(r"(-?[\d.,]+)\s*[~∼-]\s*(-?[\d.,]+)", c)
        if m and to_num(m.group(1)) is not None and to_num(m.group(2)) is not None:
            ranges.append((to_num(m.group(1)), to_num(m.group(2))))
        elif to_num(c) is not None:
            codes.append(to_num(c))
    has_box = (g["code"].str.strip() == "").any()
    for y, d in data.items():
        if key not in d.columns:
            continue
        col = d[key]
        if col.dtype == object:  # 문자형 변수는 건너뜀
            continue
        vals = col.dropna().unique()
        if not codes and not ranges:  # 연속형(범위·코드 표기 없음)
            continue
        bad = sorted(v for v in vals if not explained(v, codes, ranges, False))
        if has_box:  # 자유 입력 변수: 특수코드 후보(8/88/888…, 9/99/999…)만 엄격히 본다
            bad = [v for v in bad if float(v).is_integer() and re.fullmatch(r"8{2,}|9{2,}", str(int(v)))]
        if bad:
            rows.append((g["var"].iloc[0], g["pdf_page"].iloc[0], y, len(vals), bad[:10]))

out = pd.DataFrame(rows, columns=["var", "pdf_page", "year", "n_distinct", "undocumented_values(<=10)"])
print(f"코드북 변수 {cb['key'].nunique()}개, 코드 행 {len(cb)}개")
in_data = set().union(*[set(d.columns) for d in data.values()])
print(f"데이터에 있는 변수 중 코드북에 있는 것: {len(in_data & set(cb['key']))} / 데이터 열(합집합) {len(in_data)}")
print("데이터에는 있는데 코드북에 없는 열:", sorted(in_data - set(cb["key"]))[:80])
print(f"\n지침서 코드로 설명 안 되는 값이 있는 변수-연도: {len(out)}")
print(out.to_string(index=False))

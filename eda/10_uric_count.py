"""고요산혈증(요산 7.0 mg/dL 이상, 남녀 공통) 인원 — 2022–23년만.

실행: python3 eda/10_uric_count.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
import data as D        # noqa: E402  2022–23만 읽는다
import features as F    # noqa: E402
import model as M       # noqa: E402

CUT = 7.0

d = D.load()
d = d[d.he_uacid.notna()]
print("요산 측정자 (전체 나이):", {y: int((d.year == y).sum()) for y in (2022, 2023)})

a = d[d.age >= 19]
preg = a.he_dprg.notna()
a = a[~preg].reset_index(drop=True)
X = F.build(a)
keep = (X.bmi.notna() & X[M.BIN].notna().all(axis=1)).values
print(f"19세 이상 {len(a) + preg.sum():,}명 → 임신 제외 {preg.sum()}명 → 앱 입력 빈 사람 제외 {(~keep).sum()}명")
a = a[keep].reset_index(drop=True)

hi = a.he_uacid >= CUT
old = ((a.sex == 1) & (a.he_uacid > 7)) | ((a.sex == 2) & (a.he_uacid > 6))
w = a.wt_itvex


def row(name, m):
    wm = w[m]
    print(f"  {name:10s} {m.sum():6,}명 · 7.0 이상 {hi[m].sum():5,}명 ({hi[m].mean():5.1%}) · "
          f"가중 {wm[hi[m]].sum() / wm.sum():5.1%} · 정확히 7.0 {(a.he_uacid[m] == CUT).sum():3}명 · "
          f"옛 기준 {old[m].sum():5,}명 ({old[m].mean():5.1%})")


print("\n대상 (19세 이상, 임신 아님, 앱 입력 있음)")
row("합계", a.year > 0)
for y in (2022, 2023):
    row(f"{y}", a.year == y)
    for s, sn in ((1, "남"), (2, "여")):
        row(f"{y} {sn}", (a.year == y) & (a.sex == s))

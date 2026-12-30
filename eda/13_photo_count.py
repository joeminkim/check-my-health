"""결과지 사진 예측 — 세 대상의 인원과 양성 (정의: docs/photo_targets.md).

자료: 2022–23년 + 2024년 학습 절반 (prep/photo_data.py → prep/data_dev24.py). 가중치 없음.
실행: python3 eda/13_photo_count.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
import photo_data as P   # noqa: E402

YEARS = (2022, 2023, 2024)
d = P.load()
X = P.features(d)
m, y = P.masks(d)


def row(name, mask, target):
    cells = []
    for yr in YEARS:
        k = mask & (d.year == yr)
        cells.append(f"{int(k.sum()):>6,} ({int(y[target][k].sum()):>4,})")
    n, p = int(mask.sum()), int(y[target][mask].sum())
    print(f"  {name:28s}" + "".join(f"{c:>17s}" for c in cells) + f"   {n:>6,} ({p:>5,} · {p / n:.1%})")


print("인원 (양성) — 2022 · 2023 · 2024 학습 절반 · 합계")
for t in P.TARGETS:
    print(f"\n[{t}] 기준 {P.CUT[t]}")
    row("사람 조건", m[t], t)
    row("+ 입력 B 있음", m[t] & X[P.INPUTS["B"]].notna().all(axis=1), t)
    row("+ 지질 3개도 있음 (A)", m[t] & X[P.INPUTS["A"]].notna().all(axis=1), t)
    full = m[t] & X[P.INPUTS["B"]].notna().all(axis=1)
    fasted = (d.he_fst >= 8)
    print(f"  공복 8시간 미만 또는 모름: {int((full & ~fasted).sum()):,}명 (B 대상 중)")
    print(f"  요단백 3단계 (B 대상): {X.upro[full].value_counts().sort_index().astype(int).to_dict()}")

print("\nEXPECT 에 넣을 값 (B·A):")
for t in P.TARGETS:
    for need in ("B", "A"):
        k = m[t] & X[P.INPUTS[need]].notna().all(axis=1)
        print(f"    ({t!r}, {need!r}): " + str({yr: (int((k & (d.year == yr)).sum()),
                                                     int(y[t][k & (d.year == yr)].sum())) for yr in YEARS}) + ",")

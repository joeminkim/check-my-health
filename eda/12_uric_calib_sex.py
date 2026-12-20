"""고요산혈증 B3 — 성별로 평균 예측확률이 실제 양성률과 맞나 (2022–23년만, 2026-12-19).

예측은 eda/05_candidates.py --uric 과 같은 겹·같은 시점 검증에서 나온 겹 밖 예측이다:
  · 조사구 단위 5겹 교차검증 (StratifiedGroupKFold, 층 = 정답 × 연도, 시드 0)
  · 2022 학습 → 2023 채점
모델은 prep/uric_model.py 의 make() (B3). 표본 집계이며 조사 가중치는 쓰지 않는다.

실행: python3 eda/12_uric_calib_sex.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prep"))
import data as D          # noqa: E402  2022–23만 읽는다
import features as F      # noqa: E402
import model as M         # noqa: E402
import uric_model as U    # noqa: E402

d = D.load()
d = d[(d.age >= 19) & d.he_dprg.isna() & d.he_uacid.notna()].reset_index(drop=True)
X = F.build(d)
keep = (X.bmi.notna() & X[M.BIN].notna().all(axis=1)).values
X, d = X[keep].reset_index(drop=True), d[keep].reset_index(drop=True)
y = (d.he_uacid >= U.CUT).astype(int).values
year = d.year.astype(int).values
psu = np.array([f"{a}_{b.decode() if isinstance(b, bytes) else b}" for a, b in zip(year, d.psu.values)])
strata = np.array([f"{a}_{b}" for a, b in zip(y, year)])
if (len(y), int(y.sum())) != U.WANT:
    raise ValueError(f"{len(y)}명 · 양성 {int(y.sum())}명 — {U.WANT}")
Xp = M.prepare(X)


def fit(idx):
    return U.make().fit(Xp.iloc[idx], y[idx])


oof = np.full(len(y), np.nan)
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xp, strata, psu):
    oof[te] = fit(tr).predict_proba(Xp.iloc[te])[:, 1]
tr, te = np.where(year == 2022)[0], np.where(year == 2023)[0]
tp = fit(tr).predict_proba(Xp.iloc[te])[:, 1]

# 05_candidates.py --uric B3 와 같은 예측인지 (교차검증 0.8277, 2022→2023 0.8272)
print(f"교차검증 AUROC {roc_auc_score(y, oof):.4f} · 2022→2023 AUROC {roc_auc_score(y[te], tp):.4f}\n")

BANDS = [0, .02, .05, .10, .20, .30, 1.0]
sex = X.sex.astype(int).values
for title, idx, p in (("교차검증 (2022–23, 10,640명)", np.arange(len(y)), oof),
                      ("2022 학습 → 2023 채점 (5,599명)", te, tp)):
    print(f"━━ {title} ━━")
    rows = []
    for s, sn in ((1, "남"), (2, "여")):
        m = sex[idx] == s
        yy, pp = y[idx][m], p[m]
        rows.append({"성별": sn, "인원": int(m.sum()), "양성": int(yy.sum()),
                     "실제 %": yy.mean() * 100, "평균 예측 %": pp.mean() * 100,
                     "차이 %p": (pp.mean() - yy.mean()) * 100,
                     "예측 합 / 양성": pp.sum() / max(yy.sum(), 1),
                     "AUROC (성별 안)": roc_auc_score(yy, pp)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for s, sn in ((1, "남"), (2, "여")):
        m = sex[idx] == s
        g = pd.cut(p[m], BANDS, right=False)
        t = pd.DataFrame({"p": p[m], "y": y[idx][m], "g": g}).groupby("g", observed=False)
        tab = pd.DataFrame({"인원": t.size(), "양성": t.y.sum(),
                            "평균 예측 %": t.p.mean() * 100, "실제 %": t.y.mean() * 100})
        print(f"\n  [{sn}] 예측 확률 구간별")
        print(tab.round(2).to_string())
    print()

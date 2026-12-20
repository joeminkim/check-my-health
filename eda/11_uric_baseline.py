"""고요산혈증(요산 7.0 mg/dL 이상)을 앱 입력 11개가 나이·성별보다 더 잘 맞히나 (2026-12-19).

정답: HE_Uacid >= 7.0, 남녀 공통 (prediction_targets.md 5절).
대상: 19세 이상, 임신 중 아님, 요산 측정됨, 앱 입력 있음 — eda/10_uric_count.py 와 같은 10,640명.
자료는 2022–2023년뿐 (prep/data.py 의 load() 가 연도를 막는다).

비교 (모두 같은 사람·같은 겹):
  · 비율표   — 학습 자료의 나이대 × 성별 양성 비율을 그대로 확률로 쓴다
  · 로지스틱 — 나이·성별  vs  앱 입력 11개 (prep/model.py ELEVEN, 당뇨 앱과 같은 파이프라인)
  · 부스팅   — 나이·성별  vs  앱 입력 11개 (결측 처리는 로지스틱과 같은 prepare)
평가: 조사구 단위 5겹 교차검증 (같은 조사구는 한 겹에만), 그리고 2022 학습 → 2023 채점.
차이의 95% 구간: 조사구를 다시 뽑는 부트스트랩 1,000번 (두 모델 짝지음).
"같은 나이·성별 안" AUROC: 나이대 × 성별 칸 안에서만 짝을 지어 잰 AUROC. 0.5 면 칸 안에서는 못 가린다.

실행: python3 eda/11_uric_baseline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prep"))
import data as D                                   # noqa: E402
import features as F                               # noqa: E402
import model as M                                  # noqa: E402

CUT = 7.0
SEED = 0
BANDS = [19, 30, 40, 50, 60, 70, 200]

d = D.load()
d = d[(d.age >= 19) & d.he_dprg.isna() & d.he_uacid.notna()].reset_index(drop=True)
X = F.build(d)
keep = (X.bmi.notna() & X[M.BIN].notna().all(axis=1)).values
d, X = d[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
y = (d.he_uacid >= CUT).astype(int).values
year = d.year.values
psu = np.array([f"{a}_{b}" for a, b in zip(year, d.psu.astype(str))])
print(f"대상 {len(y):,}명 · 7.0 이상 {y.sum():,}명 ({y.mean():.1%}) · 조사구 {len(set(psu))}곳")


class RateTable:
    """학습 자료의 나이대 × 성별 양성 비율. 학습에 없는 칸은 전체 비율."""
    def fit(self, Z, t):
        c = cell_of(Z)
        self.r = pd.Series(t).groupby(c).mean().to_dict()
        self.all = t.mean()
        return self

    def predict_proba(self, Z):
        p = np.array([self.r.get(c, self.all) for c in cell_of(Z)])
        return np.c_[1 - p, p]


def cell_of(Z):
    return pd.cut(Z.age, BANDS, right=False, labels=False).astype(int).values * 10 + Z.sex.astype(int).values


cell = cell_of(X)


def logit(cols):
    return lambda: M.make(cols), lambda Z: M.prepare(Z, cols)


def boost(cols):
    return lambda: HistGradientBoostingClassifier(random_state=SEED), lambda Z: M.prepare(Z, cols)


AGESEX = ["age", "sex"]
MODELS = {
    "비율표 (나이대×성별)": (RateTable, lambda Z: Z[AGESEX]),
    "로지스틱 나이·성별":   logit(AGESEX),
    "로지스틱 11개":        logit(M.ELEVEN),
    "부스팅 나이·성별":     boost(AGESEX),
    "부스팅 11개":          boost(M.ELEVEN),
}
PAIRS = [("로지스틱 나이·성별", "로지스틱 11개"), ("부스팅 나이·성별", "부스팅 11개"),
         ("비율표 (나이대×성별)", "로지스틱 11개")]


def within_auc(t, p, c):
    """칸 안에서만 짝지은 AUROC = 칸별 AUROC 를 (양성 × 음성) 짝 수로 가중 평균."""
    num = den = 0.0
    for k in np.unique(c):
        m = c == k
        npos, nneg = t[m].sum(), (1 - t[m]).sum()
        if npos and nneg:
            num += roc_auc_score(t[m], p[m]) * npos * nneg
            den += npos * nneg
    return num / den


def diff_ci(t, p0, p1, g, n=1000):
    rng = np.random.default_rng(SEED)
    ug = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in ug}
    out = []
    for _ in range(n):
        i = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        out.append(roc_auc_score(t[i], p1[i]) - roc_auc_score(t[i], p0[i]))
    return np.percentile(out, [2.5, 97.5])


def evaluate(title, te, P):
    t, c, g = y[te], cell[te], psu[te]
    men = X.sex.values[te] == 1
    print(f"\n[{title}] 채점 {te.sum() if te.dtype == bool else len(te):,}명 · 실제 양성 {t.mean():.1%}")
    print(f"  {'모델':22s} AUROC  같은칸안  남성만  평균확률")
    for name, p in P.items():
        print(f"  {name:22s} {roc_auc_score(t, p):.3f}  {within_auc(t, p, c):.3f}   "
              f"{roc_auc_score(t[men], p[men]):.3f}  {p.mean():.1%}")
    for a, b in PAIRS:
        lo, hi = diff_ci(t, P[a], P[b], g)
        diff = roc_auc_score(t, P[b]) - roc_auc_score(t, P[a])
        print(f"  {b} − {a}: {diff:+.3f} (95% {lo:+.3f} ~ {hi:+.3f})")


def fit_predict(name, tr, te):
    mk, px = MODELS[name]
    tr, te = np.flatnonzero(tr) if tr.dtype == bool else tr, np.flatnonzero(te) if te.dtype == bool else te
    return mk().fit(px(X.iloc[tr]), y[tr]).predict_proba(px(X.iloc[te]))[:, 1]


# 조사구 단위 5겹 교차검증 (양성 비율과 연도를 겹마다 비슷하게)
strata = np.array([f"{a}_{b}" for a, b in zip(y, year)])
P = {k: np.zeros(len(y)) for k in MODELS}
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, strata, psu):
    for name in MODELS:
        P[name][te] = fit_predict(name, tr, te)
evaluate("조사구 단위 5겹 교차검증, 2022–23", np.ones(len(y), bool), P)

tr, te = year == 2022, year == 2023
evaluate("2022 학습 → 2023 채점", te, {k: fit_predict(k, tr, te) for k in MODELS})

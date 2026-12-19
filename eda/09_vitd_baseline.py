"""비타민D 결핍(< 12 ng/mL)을 생활습관 입력이 나이·성별보다 더 잘 맞히나 (2026-12-19).

정답: 25(OH)D2 + 25(OH)D3 < 12 ng/mL. 검출한계 아래 D2 는 0 (prediction_targets.md 4절).
대상: 19세 이상, 임신 중 아님, D3 측정됨, 체질량지수 있음, 고혈압·이상지질 진단 답이 있음. 자료는 2022–2023년뿐이다
      (prep/data.py 의 load() 가 연도를 막는다).

비교 두 가지. 각 쌍은 같은 사람·같은 겹을 쓴다.
  · 로지스틱 — 나이·성별  vs  당뇨 앱의 입력 11개 (prep/model.py ELEVEN)
  · 부스팅   — 나이·성별  vs  prep/features.py 가 만드는 입력 18개 전부 (결측 그대로)
평가: 5겹 교차검증, 그리고 2022 학습 → 2023 채점 (--dev24 는 아래 실행 참고).
차이의 95% 구간은 같은 사람을 다시 뽑는 부트스트랩 1,000번.

실행:  python3 eda/09_vitd_baseline.py           2022–23년
      python3 eda/09_vitd_baseline.py --dev24   + 2024년 학습 절반 (prep/data_dev24.py, 당뇨 때와 같은 방식)
            교차검증은 합친 자료로, 시점 검증은 2022–23 → 2024 학습 절반.
            2024년은 40세 이상만 비타민D를 쟀다 — 비교용으로 2022→2023 의 40세 이상도 낸다.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prep"))
import data as D                                   # noqa: E402
import features as F                               # noqa: E402
import model as M                                  # noqa: E402

CUT = 12.0
SEED = 0
DEV24 = "--dev24" in sys.argv

if DEV24:
    import data_dev24 as V                         # noqa: E402  test 절반은 이 안에서 버린다
    d = V.load()
else:
    d = D.load()
d = d[(d.age >= 19) & d.he_dprg.isna() & d.he_d3.notna()].reset_index(drop=True)
X = F.build(d)
keep = (X.bmi.notna() & X[M.BIN].notna().all(axis=1)).values   # 고혈압·이상지질 진단이 빈 2명 제외
d, X = d[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
y = ((d.he_d3 + d.he_d2.fillna(0)) < CUT).astype(int).values
year = d.year.values

print(f"대상 {len(y):,}명 · 결핍 {y.sum():,}명 ({y.mean():.1%})")
for yr in sorted(set(year)):
    m = year == yr
    print(f"  {yr}: {m.sum():,}명 · 결핍 {y[m].sum():,}명 ({y[m].mean():.1%})")


def logit(cols):
    return lambda: M.make(cols), lambda Z: M.prepare(Z, cols)


def boost(cols):
    return (lambda: HistGradientBoostingClassifier(random_state=SEED),
            lambda Z: Z[cols])


PAIRS = {
    "로지스틱": (logit(["age", "sex"]), logit(M.ELEVEN), "앱 입력 11개"),
    "부스팅":   (boost(["age", "sex"]), boost(F.MODEL_INPUTS), "입력 18개"),
}


def diff_ci(yt, p_base, p_full, n=1000):
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(yt), len(yt))
        if yt[i].min() == yt[i].max():
            continue
        out.append(roc_auc_score(yt[i], p_full[i]) - roc_auc_score(yt[i], p_base[i]))
    return np.percentile(out, [2.5, 97.5])


def report(title, yt, p_base, p_full, name):
    a0, a1 = roc_auc_score(yt, p_base), roc_auc_score(yt, p_full)
    lo, hi = diff_ci(yt, p_base, p_full)
    print(f"  {title:12s} 나이·성별 {a0:.3f} → {name} {a1:.3f}  "
          f"차이 {a1 - a0:+.3f} (95% {lo:+.3f} ~ {hi:+.3f})")


cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
for kind, ((mk0, px0), (mk1, px1), name) in PAIRS.items():
    print(f"\n[{kind}]")
    p0 = cross_val_predict(mk0(), px0(X), y, cv=cv, method="predict_proba")[:, 1]
    p1 = cross_val_predict(mk1(), px1(X), y, cv=cv, method="predict_proba")[:, 1]
    report("교차검증", y, p0, p1, name)

    old40 = (year == 2023) & (X.age >= 40).values
    splits = [("2022→2023", year == 2022, year == 2023)]
    if DEV24:
        splits += [("2022→2023 40+", year == 2022, old40),
                   ("22–23→2024", year < 2024, year == 2024)]
    for title, tr, te in splits:
        q0 = mk0().fit(px0(X[tr]), y[tr]).predict_proba(px0(X[te]))[:, 1]
        q1 = mk1().fit(px1(X[tr]), y[tr]).predict_proba(px1(X[te]))[:, 1]
        report(title, y[te], q0, q1, name)

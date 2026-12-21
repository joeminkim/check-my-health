"""결과지 사진 예측 — 결과지 수치가 나이·성별보다 잘 맞히나 (규칙: docs/photo_targets.md "평가 규칙").

비교 (같은 사람 · 같은 겹):
  기본          나이·성별  vs  B (결과지 11개 + 나이·성별)
  --lipid       B          vs  A (B + 총콜레스테롤·HDL·중성지방)
평가
  교차검증   2022–23 + 2024 학습 절반, 조사구 단위 5겹 (층 = 정답 × 연도)
  시점 검증  2022–23 학습 → 2024 학습 절반 채점
합격: AUROC 차이(뒤 − 앞)의 95% 구간 하한이 두 평가 모두에서 0 초과.
구간: 같은 사람끼리, 연도 안에서 조사구를 2,000번 다시 뽑는다 (eda/05_candidates.py 의 boot 와 같은 방식).
Brier·평균 예측·상위 10/20/30% 가 찾는 양성은 기록만 한다 (D-049).

실행: python3 eda/14_photo_baseline.py [--lipid]
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
import photo_data as P   # noqa: E402

LIPID = "--lipid" in sys.argv
BASE, CAND = ("B", "A") if LIPID else ("age_sex", "B")
BOOT, SEED, TOPS = 2000, 0, (0.1, 0.2, 0.3)


def make(cols):
    num = [c for c in cols if c not in ("male", "upro")]
    blocks = [("연속", StandardScaler(), num)]
    if "male" in cols:
        blocks.append(("성별", "passthrough", ["male"]))
    if "upro" in cols:
        blocks.append(("요단백", OneHotEncoder(categories=[P.UPRO_LEVELS]), ["upro"]))
    return Pipeline([("준비", ColumnTransformer(blocks)), ("모델", LogisticRegression(max_iter=2000))])


def fit_predict(cols, X, y, tr, te):
    return make(cols).fit(X.iloc[tr][cols], y[tr]).predict_proba(X.iloc[te][cols])[:, 1]


def boot(y, p1, p0, year, psu):
    """(차이, 하한, 상한). 연도 안에서 조사구를 다시 뽑는다. 순서는 정렬로 못 박는다."""
    groups = {}
    for j, (yr, q) in enumerate(zip(year, psu)):
        groups.setdefault(yr, {}).setdefault(q, []).append(j)
    blocks = {yr: [np.array(g[q]) for q in sorted(g)] for yr, g in sorted(groups.items())}
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(BOOT):
        jj = np.concatenate([np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])
                             for bl in blocks.values()])
        d.append(roc_auc_score(y[jj], p1[jj]) - roc_auc_score(y[jj], p0[jj]))
    return roc_auc_score(y, p1) - roc_auc_score(y, p0), *np.percentile(d, [2.5, 97.5])


def record(y, p):
    out = {"AUROC": f"{roc_auc_score(y, p):.4f}", "Brier": f"{brier_score_loss(y, p):.4f}",
           "평균 예측": f"{p.mean():.2%}", "실제": f"{y.mean():.2%}"}
    for t in TOPS:
        k = int(len(y) * t)
        out[f"상위{t:.0%} 양성"] = int(y[np.argsort(-p, kind="stable")[:k]].sum())
    return out


d = P.load()
print(f"비교: {P.INPUTS[BASE]}\n  vs  {P.INPUTS[CAND]}\n")
summary = []
for target in P.TARGETS:
    _, X, y, year, psu = P.cohort(target, d, need=CAND)
    strata = np.array([f"{a}_{b}" for a, b in zip(y, year)])
    cv = {m: np.zeros(len(y)) for m in (BASE, CAND)}
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, strata, psu):
        for m in cv:
            cv[m][te] = fit_predict(P.INPUTS[m], X, y, tr, te)
    tr, te = np.flatnonzero(year < 2024), np.flatnonzero(year == 2024)
    tc = {m: fit_predict(P.INPUTS[m], X, y, tr, te) for m in (BASE, CAND)}

    print(f"━━ {target} (기준 {P.CUT[target]}) — {len(y):,}명 · 양성 {int(y.sum()):,}명 ━━")
    passed = True
    for ev, idx, pred in (("교차검증", np.arange(len(y)), cv), ("2022–23→2024", te, tc)):
        yy = y[idx]
        print(f"  [{ev}] {len(yy):,}명 · 양성 {int(yy.sum()):,}명")
        for m in (BASE, CAND):
            print(f"    {m:8s} {record(yy, pred[m])}")
        diff, lo, hi = boot(yy, pred[CAND], pred[BASE], year[idx], psu[idx])
        ok = lo > 0
        passed &= ok
        print(f"    AUROC 차이 {CAND} − {BASE}: {diff:+.4f} [{lo:+.4f}, {hi:+.4f}]  {'통과' if ok else '불통과'}")
        summary.append((target, ev, diff, lo, hi))
    print(f"  ⇒ {'합격' if passed else '불합격'} (두 평가 모두 하한 > 0)\n")

print("요약 (AUROC 차이 [95%])")
for t, ev, dd, lo, hi in summary:
    print(f"  {t:6s} {ev:14s} {dd:+.4f} [{lo:+.4f}, {hi:+.4f}]")

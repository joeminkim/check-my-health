"""결과지 사진 예측 — 로지스틱 대 다른 모델 (규칙: docs/photo_targets.md "다른 모델 비교 — 규칙").

입력은 모두 B. 후보: S3·S5(스플라인 로지스틱) · EBM · HGB (prep/photo_model.py).
평가: eda/14_photo_baseline.py 와 같은 겹 — 교차검증 5겹(2022–23 + 2024 학습 절반) · 2022–23 → 2024 학습 절반.
교체: 후보 − 로지스틱 AUROC 차이의 95% 하한이 두 평가 모두에서 0 초과. 여럿이면 S3 → S5 → EBM → HGB 순.

실행: python3 eda/15_photo_candidates.py
      python3 eda/15_photo_candidates.py --xgb   로지스틱 대 D1C XGBoost (탐색 — 첫 비교 결과를 본 뒤 더함)
"""
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
import photo_data as P   # noqa: E402
import photo_model as PM  # noqa: E402

XGB = "--xgb" in sys.argv
KINDS = ["logit", "xgb"] if XGB else ["logit", "s3", "s5", "ebm", "hgb"]   # 뒤의 넷은 단순한 순서
COLS = P.INPUTS["B"]


def record(y, p):
    out = {"AUROC": round(roc_auc_score(y, p), 4), "Brier": round(brier_score_loss(y, p), 4),
           "예측/실제": f"{p.mean():.2%}/{y.mean():.2%}"}
    for t in (0.1, 0.2, 0.3):
        out[f"상위{t:.0%}"] = int(y[np.argsort(-p, kind="stable")[:int(len(y) * t)]].sum())
    return out


d = P.load()
final = {}
for target in P.TARGETS:
    t0 = time.time()
    _, X, y, year, psu = P.cohort(target, d, need="B")
    strata = np.array([f"{a}_{b}" for a, b in zip(y, year)])
    cv = {k: np.zeros(len(y)) for k in KINDS}
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=PM.SEED).split(X, strata, psu):
        for k in KINDS:
            cv[k][te] = PM.fit_predict(COLS, X, y, tr, te, k, psu, strata)
    tr, te = np.flatnonzero(year < 2024), np.flatnonzero(year == 2024)
    tc = {k: PM.fit_predict(COLS, X, y, tr, te, k, psu, strata) for k in KINDS}

    print(f"\n━━ {target} — {len(y):,}명 · 양성 {int(y.sum()):,}명 ({time.time() - t0:.0f}초) ━━")
    passed = {k: True for k in KINDS[1:]}
    for ev, idx, pred in (("교차검증", np.arange(len(y)), cv), ("2022–23→2024", te, tc)):
        yy = y[idx]
        print(f"  [{ev}] {len(yy):,}명 · 양성 {int(yy.sum()):,}명")
        for k in KINDS:
            print(f"    {k:6s} {record(yy, pred[k])}")
        for k in KINDS[1:]:
            diff, lo, hi = PM.boot(yy, pred[k], pred["logit"], year[idx], psu[idx])
            passed[k] &= lo > 0
            print(f"    {k} − logit: {diff:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    winners = [k for k in KINDS[1:] if passed[k]]
    final[target] = winners[0] if winners else "logit"
    print(f"  ⇒ 통과: {winners or '없음'} → {final[target]}")

print("\n결정" + (" (탐색 — 교체 근거로 쓰지 않는다)" if XGB else "") + ":", final)
if XGB:
    import pandas as pd
    print("\nXGBoost 가 학습 자료 안에서 고른 설정 (대상마다 교차검증 5겹, 그다음 시점 검증):")
    print(pd.DataFrame(PM.XGBD1C.LOG).to_string())

"""결과지 사진 예측 — 모델과 평가 도구 (eda/14·15 가 함께 쓴다).

make(cols, kind)
  logit   표준화 + L2 로지스틱 (기존 앱과 같은 C=1)
요단백은 3단계 원핫, 성별은 0/1. 입력 열 이름은 prep/photo_data.py 의 INPUTS.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import photo_data as P

SEED, BOOT = 0, 2000
KINDS = ("logit",)


def _num(cols):
    return [c for c in cols if c not in ("male", "upro")]


def make(cols, kind="logit"):
    if kind == "logit":
        cont = ("연속", StandardScaler(), _num(cols))
    else:
        raise ValueError(kind)
    blocks = [cont]
    if "male" in cols:
        blocks.append(("성별", "passthrough", ["male"]))
    if "upro" in cols:
        blocks.append(("요단백", OneHotEncoder(categories=[P.UPRO_LEVELS]), ["upro"]))
    return Pipeline([("준비", ColumnTransformer(blocks)), ("모델", LogisticRegression(max_iter=2000))])


def fit_predict(cols, X, y, tr, te, kind="logit"):
    return make(cols, kind).fit(X.iloc[tr][cols], y[tr]).predict_proba(X.iloc[te][cols])[:, 1]


def boot(y, p1, p0, year, psu, metric=roc_auc_score):
    """(차이 p1 − p0, 하한, 상한). 같은 사람끼리, 연도 안에서 조사구를 BOOT 번 다시 뽑는다.
    순서는 정렬로 못 박는다 (eda/05_candidates.py 의 boot 와 같은 방식)."""
    groups = {}
    for j, (yr, q) in enumerate(zip(year, psu)):
        groups.setdefault(yr, {}).setdefault(q, []).append(j)
    blocks = {yr: [np.array(g[q]) for q in sorted(g)] for yr, g in sorted(groups.items())}
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(BOOT):
        jj = np.concatenate([np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])
                             for bl in blocks.values()])
        d.append(metric(y[jj], p1[jj]) - metric(y[jj], p0[jj]))
    return metric(y, p1) - metric(y, p0), *np.percentile(d, [2.5, 97.5])

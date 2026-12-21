"""결과지 사진 예측 — 모델과 평가 도구 (eda/14·15 가 함께 쓴다).

make(cols, kind)
  logit   표준화 + L2 로지스틱 (기존 앱과 같은 C=1)
  s3, s5  연속값을 3차 스플라인(굽힘점 3·5개, 분위수 위치)으로 넣은 로지스틱
  ebm     Explainable Boosting Machine (interpret-core 기본값)
  hgb     sklearn HistGradientBoosting (기본값, 조기 종료는 학습 자료의 10% 로)
xgb (fit_predict 의 kind)  당뇨 비교의 D1C 와 같은 튜닝 XGBoost — XGBD1C. 조사구가 필요하다.
요단백은 3단계 원핫, 성별은 0/1. 입력 열 이름은 prep/photo_data.py 의 INPUTS.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

import photo_data as P

SEED, BOOT = 0, 2000
KINDS = ("logit", "s3", "s5", "ebm", "hgb")


def _num(cols):
    return [c for c in cols if c not in ("male", "upro")]


def make(cols, kind="logit"):
    if kind == "ebm":
        from interpret.glassbox import ExplainableBoostingClassifier
        return ExplainableBoostingClassifier(
            feature_types=["nominal" if c in ("male", "upro") else "continuous" for c in cols],
            random_state=SEED)
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            categorical_features=[c == "upro" for c in cols], early_stopping=True, random_state=SEED)
    if kind == "logit":
        cont = ("연속", StandardScaler(), _num(cols))
    elif kind in ("s3", "s5"):
        cont = ("곡선", SplineTransformer(n_knots=int(kind[1]), degree=3, knots="quantile",
                                        extrapolation="linear", include_bias=False), _num(cols))
    else:
        raise ValueError(kind)
    blocks = [cont]
    if "male" in cols:
        blocks.append(("성별", "passthrough", ["male"]))
    if "upro" in cols:
        blocks.append(("요단백", OneHotEncoder(categories=[P.UPRO_LEVELS]), ["upro"]))
    return Pipeline([("준비", ColumnTransformer(blocks)), ("모델", LogisticRegression(max_iter=2000))])


class XGBD1C:
    """당뇨 비교의 D1C 와 같은 XGBoost (eda/05_candidates.py TunedXGB("cv", refit=True)).
    설정 12개 × 학습률 0.05 · 최대 2,000그루. 학습 자료 안에서만 조사구 3겹(층 = 정답 × 연도)의
    같은 라운드 평균 log loss 로 설정과 나무 수를 함께 고르고(50라운드 대기), 그 나무 수로 학습 자료 전체를 다시 학습한다.
    입력: 연속값 그대로, 성별 0/1, 요단백 3단계 원핫(보기 고정 — 자료에서 배우는 값이 없다)."""
    GRID = [dict(max_depth=d, min_child_weight=w, subsample=s)
            for d in (1, 2, 3) for w in (1, 10) for s in (1.0, 0.8)]
    LOG = []

    def __init__(self, cols):
        self.cols = cols

    def _z(self, X):
        Z = [X[c].to_numpy(float)[:, None] for c in self.cols if c != "upro"]
        if "upro" in self.cols:
            Z.append(np.stack([(X.upro == v).to_numpy(float) for v in P.UPRO_LEVELS], axis=1))
        return np.hstack(Z).astype(np.float32)

    def fit(self, X, y, groups, strata):
        import xgboost as xgb
        from sklearn.model_selection import StratifiedGroupKFold
        Z = self._z(X)
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(Z, strata, groups))
        curves = []
        for cfg in self.GRID:
            h = xgb.cv(dict(objective="binary:logistic", eta=0.05, eval_metric="logloss", seed=SEED, **cfg),
                       xgb.DMatrix(Z, label=y), num_boost_round=2000, folds=inner, early_stopping_rounds=50)
            c = h["test-logloss-mean"].to_numpy()
            if int(c.argmin()) != len(c) - 1:
                raise ValueError("xgb.cv 가 평균이 가장 낮은 라운드에서 자르지 않았다")
            curves.append(c)
        k = int(np.argmin([c[-1] for c in curves]))             # 같으면 앞의 것 = 단순한 쪽
        self.cfg, self.n_trees = self.GRID[k], len(curves[k])
        self.m = xgb.XGBClassifier(n_estimators=self.n_trees, learning_rate=0.05, random_state=SEED,
                                   **self.cfg).fit(Z, y)
        self.LOG.append({**self.cfg, "나무 수": self.n_trees, "안쪽 log loss": round(float(curves[k][-1]), 5),
                         "학습 인원": len(y)})
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self._z(X))


def fit_predict(cols, X, y, tr, te, kind="logit", psu=None, strata=None):
    if kind == "xgb":
        m = XGBD1C(cols).fit(X.iloc[tr][cols], y[tr], psu[tr], strata[tr])
        return m.predict_proba(X.iloc[te][cols])[:, 1]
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

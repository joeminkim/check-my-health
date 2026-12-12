"""후보 모델 비교 — 현행 모델 (A) 대 스플라인 로지스틱 (B3, B5) · EBM 6가지 (C).

규칙은 결과를 보기 전에 적었다: archive/모델비교_사전기록_2026-12-12.md
  · 주지표 AUROC. 교차검증과 2022→2023 **둘 다에서** 차이의 95% 구간 하한이 0 을 넘어야 교체.
  · 보정·상위 20% 포착·Brier·log loss 는 기록만 한다. 고르는 데 쓰지 않는다.
  · 결과가 비슷하면 단순한 모델.

자료는 2022–2023년뿐이다 (prep/data.py 가 hn22·hn23 만 읽는다). 2024년은 열지 않는다.

실행:  python3 eda/05_candidates.py
      EBM 은 `interpret` 가 필요하다. 프로젝트 환경에는 없어서, 2026-12-12 실행은
      interpret-core 0.7.8 을 깐 별도 환경(sklearn 1.9.1·numpy 2.4.6·pandas 3.0.5 로 맞춤)에서 했다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prep"))
import data as D        # noqa: E402
import features as F    # noqa: E402
import model as M       # noqa: E402

TOP, BOOT, SEED = 0.20, 2000, 0
BANDS = [0, .05, .10, .15, .20, .30, 1.0]          # D-049 과 같은 보기용 경계 — 고르는 데 안 쓴다


# ── 자료 ─────────────────────────────────────────────────────────────────────
ch, y = D.load_cohort()
y = np.asarray(y)
X = F.build(ch)
keep = X["bmi"].notna().values                     # 체질량지수 결측 132명 제외 — D-047
X, ch, y = X[keep].reset_index(drop=True), ch[keep].reset_index(drop=True), y[keep]
if (len(X), int(y.sum())) != (9124, 1210):
    raise ValueError(f"{len(X)}명 · 양성 {int(y.sum())}명 — 9,124·1,210 이어야 한다")
Xp = M.prepare(X)


def text(s):
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in s])


year = ch.year.astype(int).values
psu = np.array([f"{a}_{b}" for a, b in zip(year, text(ch.psu.values))])
strata = np.array([f"{a}_{b}" for a, b in zip(y, year)])     # 04_baseline 과 같은 겹


# ── 모델 ─────────────────────────────────────────────────────────────────────
def spline(k):
    return Pipeline([
        ("준비", ColumnTransformer([
            ("곡선", SplineTransformer(n_knots=k, degree=3, knots="quantile",
                                     extrapolation="linear", include_bias=False), M.CONT),
            ("이진", "passthrough", M.BIN),
            ("범주", OneHotEncoder(categories=[M.CATS[c] for c in M.CAT]), M.CAT)])),
        ("모델", LogisticRegression(max_iter=2000))])


def ebm(inter, bins):
    from interpret.glassbox import ExplainableBoostingClassifier
    types = ["continuous" if c in M.CONT else "nominal" for c in M.ELEVEN]   # Xp 의 열 순서
    return ExplainableBoostingClassifier(feature_types=types, interactions=inter,
                                         max_bins=bins, random_state=0)


MODELS = {"A 현행": M.make, "B3 스플라인(3)": lambda: spline(3), "B5 스플라인(5)": lambda: spline(5)}
for i in (0, 3, 10):                       # 사전 기록의 순서 = 단순한 순서
    for b in (32, 1024):
        MODELS[f"C EBM(상호{i},칸{b})"] = (lambda i=i, b=b: ebm(i, b))


def fit(name, idx):
    m = MODELS[name]().fit(Xp.iloc[idx], y[idx])
    if name.startswith("B"):                       # 분위수 굽힘점이 겹치면 곡선이 깨진다
        st = m.named_steps["준비"].named_transformers_["곡선"]
        for var, bs in zip(M.CONT, st.bsplines_):
            t = bs.t[st.degree:-st.degree]
            if len(np.unique(np.round(t, 9))) != len(t):
                raise ValueError(f"{name} {var} 굽힘점이 겹쳤다: {t}")
    return m


# ── 두 평가 ──────────────────────────────────────────────────────────────────
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xp, strata, psu))
tr22, te23 = np.where(year == 2022)[0], np.where(year == 2023)[0]

pred = {"교차검증": {}, "2022→2023": {}}
knots = {}
for name in MODELS:
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        oof[te] = fit(name, tr).predict_proba(Xp.iloc[te])[:, 1]
    if np.isnan(oof).any():
        raise ValueError(f"{name}: 겹 밖 예측이 비었다")
    pred["교차검증"][name] = oof
    m22 = fit(name, tr22)
    pred["2022→2023"][name] = m22.predict_proba(Xp.iloc[te23])[:, 1]
    if name.startswith("B"):
        st = m22.named_steps["준비"].named_transformers_["곡선"]
        knots[name] = {v: np.round(bs.t[st.degree:-st.degree], 2).tolist()
                       for v, bs in zip(M.CONT, st.bsplines_)}
idx = {"교차검증": np.arange(len(y)), "2022→2023": te23}


# ── 지표 ─────────────────────────────────────────────────────────────────────
def calib(p, yy):
    """보정 절편(기울기 1 로 고정했을 때)과 기울기. 1·0 이면 잘 맞는다."""
    lp = np.log(p / (1 - p))
    slope = LogisticRegression(C=np.inf).fit(lp[:, None], yy).coef_[0, 0]
    icpt = brentq(lambda a: (1 / (1 + np.exp(-(a + lp)))).sum() - yy.sum(), -5, 5)
    return icpt, slope


def scores(p, yy):
    k = int(len(yy) * TOP)
    a, b = calib(p, yy)
    return {"AUROC": roc_auc_score(yy, p), "Brier": brier_score_loss(yy, p),
            "log loss": log_loss(yy, p), "보정 절편": a, "보정 기울기": b,
            "평균 예측%": p.mean() * 100, "실제%": yy.mean() * 100,
            f"상위{TOP:.0%} 양성": int(yy[np.argsort(-p)[:k]].sum())}


def boot_diff(ev, cand, base="A 현행"):
    """같은 사람에서 AUROC 차이. 연도 안에서 조사구를 다시 뽑는다."""
    ii0 = idx[ev]
    p1, p0, yy = pred[ev][cand], pred[ev][base], y[ii0]
    groups = {}
    for j, (yr, q) in enumerate(zip(year[ii0], psu[ii0])):
        groups.setdefault(yr, {}).setdefault(q, []).append(j)
    # 순서를 못 박는다 — set·dict 순서에 기대면 시드를 고정해도 재현되지 않는다 (D-049 §6)
    blocks = {yr: [np.array(g[q]) for q in sorted(g)] for yr, g in sorted(groups.items())}
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(BOOT):
        jj = np.concatenate([np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])
                             for bl in blocks.values()])
        d.append(roc_auc_score(yy[jj], p1[jj]) - roc_auc_score(yy[jj], p0[jj]))
    d = np.array(d)
    return roc_auc_score(yy, p1) - roc_auc_score(yy, p0), *np.percentile(d, [2.5, 97.5])


def bands(p, yy):
    g = pd.cut(p, BANDS, right=False)
    t = pd.DataFrame({"p": p, "y": yy, "g": g}).groupby("g", observed=False)
    return pd.DataFrame({"인원": t.size(), "평균 예측%": t.p.mean() * 100,
                         "실제%": t.y.mean() * 100}).assign(**{"차이%p": lambda d: d["평균 예측%"] - d["실제%"]})


# ── 출력 ─────────────────────────────────────────────────────────────────────
pd.set_option("display.width", 200)
print(f"대상 {len(y):,}명 · 양성 {int(y.sum()):,}명 · 조사구 {len(set(psu))}개\n")
print("2022년 학습 모델의 굽힘점 (사람 수 기준):")
for n, kv in knots.items():
    print(f"  {n}: {kv}")

for ev in pred:
    yy = y[idx[ev]]
    print(f"\n━━ {ev} — {len(yy):,}명, 양성 {int(yy.sum()):,}명 ━━")
    print(pd.DataFrame({n: scores(p, yy) for n, p in pred[ev].items()}).T.round(4).to_string())

print("\n━━ AUROC 차이 (후보 − A), 같은 사람 · 조사구 다시 뽑기", BOOT, "번 ━━")
rows = {}
for cand in [n for n in MODELS if n != "A 현행"]:
    r = {}
    for ev in pred:
        d, lo, hi = boot_diff(ev, cand)
        r[f"{ev} 차이"], r[f"{ev} 95%"] = round(d, 4), f"[{lo:+.4f}, {hi:+.4f}]"
        r[f"{ev} 통과"] = lo > 0
    r["교체 조건(둘 다 통과)"] = r["교차검증 통과"] and r["2022→2023 통과"]
    rows[cand] = r
print(pd.DataFrame(rows).T.to_string())

for ev in pred:
    yy = y[idx[ev]]
    print(f"\n━━ 확률 구간별 ({ev}) — 보기용 ━━")
    for n, p in pred[ev].items():
        print(f"[{n}]")
        print(bands(p, yy).round(2).to_string())

"""후보 모델 비교 — 현행 모델 (A) 대 스플라인 로지스틱 (B3, B5) · EBM 6가지 (C) · XGBoost (D).

규칙은 결과를 보기 전에 적었다: archive/모델비교_사전기록_2026-12-12.md
  · 주지표 AUROC. 교차검증과 2022→2023 **둘 다에서** 차이의 95% 구간 하한이 0 을 넘어야 교체.
  · 보정·상위 20% 포착·Brier·log loss 는 기록만 한다. 고르는 데 쓰지 않는다.
  · 결과가 비슷하면 단순한 모델.

자료는 기본이 2022–2023년이다 (prep/data.py). `--dev24` 를 주면 2024년 학습 절반을 더한다.
2024년 test 절반은 열지 않는다.

실행:  python3 eda/05_candidates.py          모두
      python3 eda/05_candidates.py D        A 와 이름이 D 로 시작하는 모델만
      python3 eda/05_candidates.py --curve B3 "C EBM(상호0,칸1024)" D
                                            비교 대신 학습 곡선 (탐색 — 선택 규칙과 무관)
      python3 eda/05_candidates.py --rounds D
                                            XGBoost 의 나무 수에 따른 log loss·AUROC (탐색)
      python3 eda/05_candidates.py --calib D1F D1C
                                            A·D1F·D1C 비교 + 2022 겹 밖 예측으로 정한 절편 보정을 2023 에 적용 (탐색)
      python3 eda/05_candidates.py --dev24 D1C
                                            2022–23 + 2024년 학습 절반(prep/data_dev24.py)으로 A·D1C 비교.
                                            시점 검증은 2022–23 → 2024 학습 절반. 계획: docs/eval_plan_dev24.md
      python3 eda/05_candidates.py --dev24 --calplot D1C     + 보정 그림 (탐색)
      python3 eda/05_candidates.py --dev24 --rounds          D1C 나무 수 곡선 (탐색)
      python3 eda/05_candidates.py --dev24 --curve B3 "C EBM(상호0,칸1024)" D1C   학습 곡선 (탐색)
                                            그림은 docs/eda_05_*_dev24.png 로 따로 저장한다
      python3 eda/05_candidates.py --uric B3 B5 D1C
                                            정답을 고요산혈증(요산 7.0 이상)으로 바꿔 A·B3·B5·D1C 비교 (2022–23).
                                            규칙: prediction_targets.md 5절
      python3 eda/05_candidates.py --uric [--dm-cohort] [--dev24] B3
                                            --dm-cohort: 사람은 당뇨 모델 대상 그대로, 정답만 요산
                                            --dev24: 2024년 학습 절반을 더한다
      EBM·XGBoost 는 interpret-core 0.7.8·xgboost 3.2.0 이 필요하다. 2026-12-13 에 프로젝트 환경
      (/opt/anaconda3, sklearn 1.9.1·numpy 2.4.6·pandas 3.0.5 그대로)에 깔았다. 그 전 실행은 같은 버전의 별도 환경.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prep"))
import data as D        # noqa: E402
import features as F    # noqa: E402
import model as M       # noqa: E402

DEV24 = "--dev24" in sys.argv                      # 2022–23 + 2024년 학습 절반 — docs/eval_plan_dev24.md
URIC = "--uric" in sys.argv                        # 정답을 고요산혈증(요산 7.0 이상)으로 — prediction_targets.md 5절
if DEV24 and "--calib" in sys.argv:
    sys.exit("--dev24 에서는 --calib 를 쓰지 않는다")
DMCOHORT = "--dm-cohort" in sys.argv               # --uric 에서 사람은 당뇨 모델 대상 그대로, 정답만 요산
SUFFIX = ("_uric" if URIC else "") + ("_dev24" if DEV24 else "")                 # 그림 파일 이름 — 기존 그림을 덮어쓰지 않는다

TOP, BOOT, SEED = 0.20, 2000, 0
BANDS = [0, .05, .10, .15, .20, .30, 1.0]          # D-049 과 같은 보기용 경계 — 고르는 데 안 쓴다


# ── 자료 ─────────────────────────────────────────────────────────────────────
if DEV24:
    import data_dev24 as V                         # noqa: E402  test 절반은 이 안에서 버린다
SRC = V if DEV24 else D
if URIC and not DMCOHORT:                          # eda/11_uric_baseline.py 와 같은 대상
    ch = SRC.load()
    ch = ch[(ch.age >= 19) & ch.he_dprg.isna() & ch.he_uacid.notna()].reset_index(drop=True)
else:
    ch, y = SRC.load_cohort()
    if URIC:                                       # 당뇨 대상 그대로 — 요산을 안 잰 사람만 뺀다
        print(f"당뇨 대상 중 요산 없음: {int(ch.he_uacid.isna().sum())}명")
        ch = ch[ch.he_uacid.notna()].reset_index(drop=True)
if URIC:
    y = (ch.he_uacid >= 7.0).astype(int).values
y = np.asarray(y)
X = F.build(ch)
keep = X["bmi"].notna().values                     # 체질량지수 결측 132명 제외 — D-047
if URIC:
    print(f"고혈압·이상지질 진단 답이 빈 사람: {int((keep & X[M.BIN].isna().any(axis=1).values).sum())}명 (제외)")
    keep = keep & X[M.BIN].notna().all(axis=1).values
X, ch, y = X[keep].reset_index(drop=True), ch[keep].reset_index(drop=True), y[keep]
WANT = {(False, False, False): (9124, 1210), (False, False, True): (11477, 1547),
        (True, False, False): (10640, 984)}.get((URIC, DMCOHORT, DEV24))
if WANT is None:
    print(f"(기대값 없음 — 처음 도는 조합) {len(X):,}명 · 양성 {int(y.sum()):,}명")
elif (len(X), int(y.sum())) != WANT:
    raise ValueError(f"{len(X)}명 · 양성 {int(y.sum())}명 — {WANT} 이어야 한다")
Xp = M.prepare(X)
if not np.array_equal(Xp.index.to_numpy(), np.arange(len(Xp))):
    raise ValueError("Xp 의 번호가 0..n-1 이 아니다 — TunedXGB 가 다른 사람을 집는다")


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

# XGBoost 입력: 원핫은 보기 목록을 못 박아 두어 자료에서 배우는 값이 없다 — 전원에 한 번 만들어도 새지 않는다
Z = ColumnTransformer([("연속", "passthrough", M.CONT), ("이진", "passthrough", M.BIN),
                       ("범주", OneHotEncoder(categories=[M.CATS[c] for c in M.CAT]), M.CAT)]
                      ).fit_transform(Xp).astype(np.float32)
GRID = [dict(max_depth=d, min_child_weight=w, subsample=s)
        for d in (1, 2, 3) for w in (1, 10) for s in (1.0, 0.8)]
XGB_LOG = []


def xgb_fit(cfg, rows, stop="auc"):
    """조기 종료 — 학습 자료에서 조사구 15% 를 떼어 그 `stop` 점수(auc 또는 logloss)로 멈춘다."""
    import xgboost as xgb
    a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(rows, groups=psu[rows]))
    m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, early_stopping_rounds=50,
                          eval_metric=stop, random_state=SEED, **cfg)
    return m.fit(Z[rows[a]], y[rows[a]], eval_set=[(Z[rows[b]], y[rows[b]])], verbose=False)


def xgb_refit(cfg, rows, n_trees):
    """조기 종료로 정한 나무 수 그대로, 학습 자료 **전체**로 다시 학습한다 (D1F)."""
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=n_trees, learning_rate=0.05, random_state=SEED,
                             **cfg).fit(Z[rows], y[rows])


def xgb_cv(cfg, rows, inner):
    """D1C — 안쪽 3겹에서 **같은 라운드의** 검증 log loss 를 평균 내고, 그 평균이 50라운드 동안
    나아지지 않으면 멈춘다. 돌려주는 곡선은 평균이 가장 낮은 라운드까지다 (xgb.cv 가 거기서 자른다)."""
    import xgboost as xgb
    h = xgb.cv(dict(objective="binary:logistic", eta=0.05, eval_metric="logloss", seed=SEED, **cfg),
               xgb.DMatrix(Z[rows], label=y[rows]), num_boost_round=2000, folds=inner,
               early_stopping_rounds=50)
    c = h["test-logloss-mean"].to_numpy()
    if int(c.argmin()) != len(c) - 1:
        raise ValueError("xgb.cv 가 평균이 가장 낮은 라운드에서 자르지 않았다")
    return c


class TunedXGB:
    """12가지 중 하나를 **학습 자료 안에서만** 고른다 (조사구 3겹, 평균 log loss).
    stop 은 조기 종료 기준 — D 는 auc, D1 은 logloss.
    refit=True 면 정한 나무 수로 학습 자료 전체를 다시 학습한다 (D1F).
    stop="cv" 는 D1C — 15% 분할 없이 안쪽 3겹 평균 곡선으로 설정과 나무 수를 함께 고르고 전체로 다시 학습한다."""

    def __init__(self, stop="auc", refit=False):
        self.stop, self.refit = stop, refit

    def fit(self, Xdf, _y):
        rows = Xdf.index.to_numpy()                      # Xp 는 0..n-1 번호다
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
                     .split(rows, strata[rows], psu[rows]))
        if self.stop == "cv":
            curves = [xgb_cv(c, rows, inner) for c in GRID]
            loss = [cv[-1] for cv in curves]
            k = int(np.argmin(loss))                     # 같으면 앞의 것 = 단순한 쪽
            best, n_trees = GRID[k], len(curves[k])
            self.m = xgb_refit(best, rows, n_trees)
        else:
            loss = [np.mean([log_loss(y[rows[te]], xgb_fit(c, rows[tr], self.stop).predict_proba(Z[rows[te]])[:, 1])
                             for tr, te in inner]) for c in GRID]
            best = GRID[int(np.argmin(loss))]            # 같으면 앞의 것 = 단순한 쪽
            self.m = xgb_fit(best, rows, self.stop)
            n_trees = self.m.best_iteration + 1
            if self.refit:
                self.m = xgb_refit(best, rows, n_trees)
        XGB_LOG.append({"단계": PHASE, "멈춤 기준": self.stop, "전체 재학습": self.refit, **best, "멈춘 나무 수": n_trees,
                        "안쪽 log loss": round(min(loss), 5), "학습 인원": len(rows)})
        return self

    def predict_proba(self, Xdf):
        return self.m.predict_proba(Z[Xdf.index.to_numpy()])


MODELS["D XGBoost(안쪽 선택)"] = TunedXGB
MODELS["D1 XGBoost(멈춤 logloss)"] = lambda: TunedXGB("logloss")
MODELS["D1F XGBoost(멈춤 logloss·전체 재학습)"] = lambda: TunedXGB("logloss", refit=True)
MODELS["D1C XGBoost(나무 수 안쪽 3겹 평균·전체 재학습)"] = lambda: TunedXGB("cv", refit=True)
CURVE = "--curve" in sys.argv
CALIB = "--calib" in sys.argv
PHASE = ""                                               # XGB_LOG 에 어느 학습인지 적는다
PICK = tuple(a for a in sys.argv[1:] if not a.startswith("--"))
if PICK:                                                 # 일부만 돌린다. A 는 늘 함께
    MODELS = {n: f for n, f in MODELS.items() if n == "A 현행" or n.startswith(PICK)}


def fit(name, idx):
    m = MODELS[name]().fit(Xp.iloc[idx], y[idx])
    if name.startswith("B"):                       # 분위수 굽힘점이 겹치면 곡선이 깨진다
        st = m.named_steps["준비"].named_transformers_["곡선"]
        for var, bs in zip(M.CONT, st.bsplines_):
            t = bs.t[st.degree:-st.degree]
            if len(np.unique(np.round(t, 9))) != len(t):
                raise ValueError(f"{name} {var} 굽힘점이 겹쳤다: {t}")
    return m


# ── 학습 곡선 (탐색) ─────────────────────────────────────────────────────────
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xp, strata, psu))
tr22, te23 = np.where(year == 2022)[0], np.where(year == 2023)[0]
TIME = "2022–23→2024" if DEV24 else "2022→2023"     # 판정에 쓰는 시점 검증
trT, teT = (np.where(year <= 2023)[0], np.where(year == 2024)[0]) if DEV24 else (tr22, te23)

# ── XGBoost 나무 수에 따른 log loss·AUROC (탐색) ─────────────────────────────
# 안쪽에서 고른 설정으로 **멈추지 않고** 2000그루까지 쌓아, AUROC 로 멈춘 자리에서 log loss 가
# 아직 내려가던 중이었는지 다시 오르던 중이었는지 본다. 같은 시드·같은 분할이라 멈춘 자리까지의
# 나무는 실제 모델과 같다. 평가 자료의 곡선은 보기만 한다 — 선택은 이미 끝났다.
if "--rounds" in sys.argv and DEV24:
    # D1C 는 안쪽 3겹 평균 log loss 곡선의 바닥에서 설정과 나무 수를 고른다. 그 곡선을 멈추지 않고
    # 2000그루까지 그리고, 같은 설정을 전체로 2000그루 학습했을 때 평가 자료 log loss 를 함께 본다.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import xgboost as xgb
    runs, rec = [(f"겹 {k + 1}", tr, te) for k, (tr, te) in enumerate(folds)] + [(TIME, trT, teT)], []
    for label, tr, te in runs:
        tuned = TunedXGB("cv", refit=True).fit(Xp.iloc[tr], None)
        cfg = {k: XGB_LOG[-1][k] for k in ("max_depth", "min_child_weight", "subsample")}
        stop = XGB_LOG[-1]["멈춘 나무 수"]
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(tr, strata[tr], psu[tr]))
        h = xgb.cv(dict(objective="binary:logistic", eta=0.05, eval_metric="logloss", seed=SEED, **cfg),
                   xgb.DMatrix(Z[tr], label=y[tr]), num_boost_round=2000, folds=inner)
        vl = h["test-logloss-mean"].to_numpy()
        if int(vl[:stop + 50].argmin()) + 1 != stop:     # 같은 곡선이어야 한다 — 다르면 이 그림은 다른 선택의 것
            raise ValueError(f"{label}: 안쪽 곡선의 바닥이 고른 나무 수 {stop} 와 다르다")
        m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, eval_metric="logloss",
                              random_state=SEED, **cfg).fit(Z[tr], y[tr], eval_set=[(Z[te], y[te])], verbose=False)
        if not np.allclose(m.predict_proba(Z[te], iteration_range=(0, stop))[:, 1],
                           tuned.m.predict_proba(Z[te])[:, 1], atol=1e-6):
            raise ValueError(f"{label}: 고른 나무 수까지의 모델이 실제 D1C 와 다르다")
        tl = np.array(m.evals_result()["validation_0"]["logloss"])
        rec.append({"학습": label, "설정": f"깊이{cfg['max_depth']}·잎{cfg['min_child_weight']}·sub{cfg['subsample']}",
                    "고른 나무": stop, "안쪽 ll @고름": vl[stop - 1], "안쪽 ll @2000": vl[-1],
                    "평가 ll @고름": tl[stop - 1], "평가 ll 최저 나무": int(tl.argmin()) + 1,
                    "평가 ll 최저": tl.min(), "평가 ll @2000": tl[-1], "_v": vl, "_t": tl})
        print(f"  {label} 끝", flush=True)
    pd.set_option("display.width", 220)
    print("\nD1C — 나무 수에 따른 log loss (안쪽 = 고르는 데 쓴 3겹 평균, 평가 = 보기만)")
    print(pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rec]).round(5).to_string())
    plt.rcParams["font.family"] = "Apple SD Gothic Neo"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for r in rec:
        hi = r["학습"] == TIME
        kw = dict(color="#c0392b" if hi else "#2471a3", lw=1.6 if hi else 1, alpha=1 if hi else .6)
        xs = np.arange(1, 2001)
        for ax, key in zip(axes, ["_v", "_t"]):
            ax.plot(xs, r[key], label=r["학습"] if key == "_v" and (hi or r["학습"] == "겹 1") else None, **kw)
            ax.plot(r["고른 나무"], r[key][r["고른 나무"] - 1], "o", ms=6, mfc="white", mec=kw["color"], mew=1.6)
    for ax, t in zip(axes, ["안쪽 3겹 평균 log loss (이것으로 골랐다)", "평가 자료 log loss (보기만)"]):
        ax.set_title(t, fontsize=10); ax.set_xlabel("나무 수"); ax.set_xscale("log"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=8, title="파랑 = 교차검증 5겹", title_fontsize=8)
    fig.suptitle("D1C — 나무를 2000그루까지 쌓았을 때 (○ = 실제로 고른 나무 수), 2022–23 + 2024 학습 절반, 탐색", fontsize=12)
    fig.tight_layout()
    out = ROOT / f"docs/eda_05_xgb_rounds{SUFFIX}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n저장: {out.relative_to(ROOT)}")
    sys.exit(0)
if "--rounds" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import xgboost as xgb
    runs, rec = [(f"겹 {k + 1}", tr, te) for k, (tr, te) in enumerate(folds)] + [("2022→2023", tr22, te23)], []
    for label, tr, te in runs:
        tuned = TunedXGB().fit(Xp.iloc[tr], None)
        cfg = {k: XGB_LOG[-1][k] for k in ("max_depth", "min_child_weight", "subsample")}
        a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(tr, groups=psu[tr]))
        m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, eval_metric=["logloss", "auc"],
                              random_state=SEED, **cfg)
        m.fit(Z[tr[a]], y[tr[a]], eval_set=[(Z[tr[b]], y[tr[b]]), (Z[te], y[te])], verbose=False)
        ev = m.evals_result()
        stop = tuned.m.best_iteration + 1
        # 멈춘 자리까지의 나무가 실제 모델과 같은지 — 다르면 이 그림은 다른 모델의 것이다
        same = np.allclose(m.predict_proba(Z[te], iteration_range=(0, stop))[:, 1],
                           tuned.m.predict_proba(Z[te])[:, 1], atol=1e-6)
        if not same:
            raise ValueError(f"{label}: 멈춘 자리까지의 나무가 실제 모델과 다르다")
        vl, va, tl = (np.array(ev["validation_0"]["logloss"]), np.array(ev["validation_0"]["auc"]),
                      np.array(ev["validation_1"]["logloss"]))
        rec.append({"학습": label, "설정": f"깊이{cfg['max_depth']}·잎{cfg['min_child_weight']}·sub{cfg['subsample']}",
                    "AUROC로 멈춘 나무": stop, "검증 log loss 최저 나무": int(vl.argmin()) + 1,
                    "검증 ll @멈춤": vl[stop - 1], "검증 ll 최저": vl.min(), "검증 ll @2000": vl[-1],
                    "평가 ll @멈춤": tl[stop - 1], "평가 ll 최저 나무": int(tl.argmin()) + 1,
                    "평가 ll 최저": tl.min(), "평가 ll @2000": tl[-1], "_v": vl, "_a": va, "_t": tl})
        print(f"  {label} 끝", flush=True)
    pd.set_option("display.width", 220)
    print("\nXGBoost — 나무 수에 따른 log loss (검증 = 멈춤 판단용 15%, 평가 = 보기만)")
    print(pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rec]).round(5).to_string())

    plt.rcParams["font.family"] = "Apple SD Gothic Neo"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for r in rec:
        hi = r["학습"] == "2022→2023"
        kw = dict(color="#c0392b" if hi else "#2471a3", lw=1.6 if hi else 1, alpha=1 if hi else .6)
        xs = np.arange(1, len(r["_v"]) + 1)
        for ax, key in zip(axes, ["_v", "_a", "_t"]):
            ax.plot(xs, r[key], label=r["학습"] if key == "_v" and (hi or r["학습"] == "겹 1") else None, **kw)
            ax.plot(r["AUROC로 멈춘 나무"], r[key][r["AUROC로 멈춘 나무"] - 1], "o", ms=6, mfc="white", mec=kw["color"], mew=1.6)
    for ax, t in zip(axes, ["검증 자료 log loss (멈춤 판단용 15%)", "검증 자료 AUROC (이것으로 멈췄다)", "평가 자료 log loss (보기만)"]):
        ax.set_title(t, fontsize=10); ax.set_xlabel("나무 수"); ax.set_xscale("log"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=8, title="파랑 = 교차검증 5겹", title_fontsize=8)
    fig.suptitle("XGBoost — 나무를 2000그루까지 쌓았을 때 (○ = AUROC 로 실제 멈춘 자리), 탐색", fontsize=12)
    fig.tight_layout()
    out = ROOT / "docs/eda_05_xgb_rounds.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n저장: {out.relative_to(ROOT)}")
    sys.exit(0)
if CURVE:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FRACS, REPS = (0.25, 0.5, 0.75, 1.0), 3
    rows_out = []
    for name in MODELS:
        for k, (tr, te) in enumerate(folds):
            units = np.array(sorted(set(psu[tr])))           # 정렬 — 재현을 못 박는다
            for f in FRACS:
                for r in range(REPS if f < 1 else 1):
                    pick = np.random.default_rng(1000 * k + r).permutation(units)[:round(len(units) * f)]
                    sub = tr[np.isin(psu[tr], pick)]          # 학습 겹에서 조사구 단위로 줄인다
                    m = fit(name, sub)
                    pv, pt = m.predict_proba(Xp.iloc[te])[:, 1], m.predict_proba(Xp.iloc[sub])[:, 1]
                    rows_out.append({"모델": name, "비율": f, "겹": k, "반복": r, "학습 인원": len(sub),
                                     "검증 AUROC": roc_auc_score(y[te], pv),
                                     "학습 AUROC": roc_auc_score(y[sub], pt),
                                     "검증 log loss": log_loss(y[te], pv),
                                     "학습 log loss": log_loss(y[sub], pt)})
        print(f"  {name} 끝", flush=True)
    lc = pd.DataFrame(rows_out)
    g = lc.groupby(["모델", "비율"])
    tab = g.agg(학습인원=("학습 인원", "mean"), 학습AUROC=("학습 AUROC", "mean"),
                검증AUROC=("검증 AUROC", "mean"), 검증AUROC_최소=("검증 AUROC", "min"),
                검증AUROC_최대=("검증 AUROC", "max"), 학습logloss=("학습 log loss", "mean"),
                검증logloss=("검증 log loss", "mean"), 검증logloss_최소=("검증 log loss", "min"),
                검증logloss_최대=("검증 log loss", "max"), 학습수=("겹", "size"))
    pd.set_option("display.width", 200)
    print("\n학습 곡선 — 교차검증 5겹, 학습 겹을 조사구 단위로 줄임 (100% 외 3번 반복)")
    print(tab.round(4).to_string())

    plt.rcParams["font.family"] = "Apple SD Gothic Neo"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, len(MODELS), figsize=(4.2 * len(MODELS), 7.6), sharey="row", squeeze=False)
    for j, name in enumerate(MODELS):
        t = tab.loc[name]
        n_ = t["학습인원"].values
        for i, (met, lab) in enumerate([("AUROC", "AUROC (높을수록 좋음)"), ("logloss", "log loss (낮을수록 좋음)")]):
            ax = axes[i, j]
            ax.plot(n_, t[f"학습{met}"], "o--", color="#999", label="학습 자료")
            ax.plot(n_, t[f"검증{met}"], "o-", color="#2471a3", label="처음 보는 자료")
            ax.fill_between(n_, t[f"검증{met}_최소"], t[f"검증{met}_최대"], color="#2471a3", alpha=.15)
            ax.grid(alpha=.3)
            if i == 0: ax.set_title(name, fontsize=10)
            else: ax.set_xlabel("학습 인원")
            if j == 0: ax.set_ylabel(lab)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"학습 곡선 — {'2022–23 + 2024 학습 절반' if DEV24 else '2022–23년'}, 탐색 (띠는 겹·반복의 최소~최대)", fontsize=12)
    fig.tight_layout()
    out = ROOT / f"docs/eda_05_learning_curve{SUFFIX}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n저장: {out.relative_to(ROOT)}")
    sys.exit(0)

# ── 두 평가 ──────────────────────────────────────────────────────────────────

pred = {"교차검증": {}, TIME: {}}
knots = {}
for name in MODELS:
    oof = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(folds):
        PHASE = f"{name.split()[0]} 교차검증 겹{k + 1}"
        oof[te] = fit(name, tr).predict_proba(Xp.iloc[te])[:, 1]
    if np.isnan(oof).any():
        raise ValueError(f"{name}: 겹 밖 예측이 비었다")
    pred["교차검증"][name] = oof
    PHASE = f"{name.split()[0]} {TIME} 학습"
    m22 = fit(name, trT)
    pred[TIME][name] = m22.predict_proba(Xp.iloc[teT])[:, 1]
    if name.startswith("B"):
        st = m22.named_steps["준비"].named_transformers_["곡선"]
        knots[name] = {v: np.round(bs.t[st.degree:-st.degree], 2).tolist()
                       for v, bs in zip(M.CONT, st.bsplines_)}
idx = {"교차검증": np.arange(len(y)), TIME: teT}

# ── 보정 그림 (탐색) — 모델마다 예측을 10분위로 묶어 평균 예측 대 실제 비율 ─────────────
if "--calplot" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Apple SD Gothic Neo"
    plt.rcParams["axes.unicode_minus"] = False
    COLORS, MARKS = ["#2471a3", "#d35400", "#1e8449", "#8e44ad"], ["o", "s", "D", "^"]
    fig, axes = plt.subplots(1, len(pred), figsize=(5.4 * len(pred), 5.2), squeeze=False)
    for ax, ev in zip(axes[0], pred):
        yy = y[idx[ev]]
        top = 0
        for j, (n, p) in enumerate(pred[ev].items()):
            g = pd.DataFrame({"p": p, "y": yy}).assign(q=lambda t: pd.qcut(t.p, 10, labels=False))
            t = g.groupby("q").agg(p=("p", "mean"), y=("y", "mean"))
            ax.plot(t.p * 100, t.y * 100, marker=MARKS[j % 4], ms=6, lw=2, color=COLORS[j % 4], label=n.split()[0])
            top = max(top, t.p.max(), t.y.max())
        lim = top * 100 * 1.08
        ax.plot([0, lim], [0, lim], color="#999", lw=1, ls="--", label="완벽한 보정")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
        ax.set_title(f"{ev} — {len(yy):,}명", fontsize=10)
        ax.set_xlabel("평균 예측 확률 (%) — 10분위"); ax.set_ylabel("실제 양성 비율 (%)"); ax.grid(alpha=.3)
        ax.legend(fontsize=9)
    fig.suptitle("보정 그림 — 점선 위 = 실제보다 낮게 예측, 아래 = 높게 예측 (탐색)", fontsize=12)
    fig.tight_layout()
    out = ROOT / f"docs/eda_05_calibration{SUFFIX}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"저장: {out.relative_to(ROOT)}\n")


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


def boot_diff(ev, cand, base="A 현행", metric=roc_auc_score):
    """같은 사람에서 지표 차이(후보 − 기준). 연도 안에서 조사구를 다시 뽑는다."""
    return boot(idx[ev], pred[ev][cand], pred[ev][base], metric)


def boot(ii0, p1, p0, metric=roc_auc_score):
    yy = y[ii0]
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
        d.append(metric(yy[jj], p1[jj]) - metric(yy[jj], p0[jj]))
    d = np.array(d)
    return metric(yy, p1) - metric(yy, p0), *np.percentile(d, [2.5, 97.5])


def ci(d, lo, hi):
    return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"


MET = [("AUROC", roc_auc_score), ("log loss", log_loss), ("Brier", brier_score_loss)]


def bands(p, yy):
    g = pd.cut(p, BANDS, right=False)
    t = pd.DataFrame({"p": p, "y": yy, "g": g}).groupby("g", observed=False)
    return pd.DataFrame({"인원": t.size(), "평균 예측%": t.p.mean() * 100,
                         "실제%": t.y.mean() * 100}).assign(**{"차이%p": lambda d: d["평균 예측%"] - d["실제%"]})


# ── 절편 보정 (탐색, --calib) ────────────────────────────────────────────────
# 2022년만 조사구 5겹으로 나눠 겹 밖 예측을 만들고(XGBoost 의 설정 선택도 그 겹의 학습 자료 안에서),
# logit 에 더할 상수 δ 하나를 정한다. 2022 전체로 학습한 모델의 2023 예측에 δ 를 그대로 더한다.
# 2023 은 평가에만 쓴다.
cal = {}
if CALIB:
    f22 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(tr22, strata[tr22], psu[tr22]))
    for name in MODELS:
        o22 = np.full(len(tr22), np.nan)
        for k, (a, b) in enumerate(f22):
            PHASE = f"{name.split()[0]} 보정용 2022 겹{k + 1}"
            o22[b] = fit(name, tr22[a]).predict_proba(Xp.iloc[tr22[b]])[:, 1]
        if np.isnan(o22).any():
            raise ValueError(f"{name}: 2022 겹 밖 예측이 비었다")
        delta = calib(o22, y[tr22])[0]                   # 기울기 1 로 고정한 절편 = 평균 예측을 실제에 맞추는 δ
        p0 = pred["2022→2023"][name].astype(float)
        p1 = 1 / (1 + np.exp(-(np.log(p0 / (1 - p0)) + delta)))
        cal[name] = dict(delta=delta, o22=o22, before=p0, after=p1)


def short(n):
    return n.split()[0]


# ── 출력 ─────────────────────────────────────────────────────────────────────
pd.set_option("display.width", 200)
print(f"대상 {len(y):,}명 · 양성 {int(y.sum()):,}명 · 조사구 {len(set(psu))}개\n")
if XGB_LOG:
    print(f"XGBoost 가 학습 자료 안에서 고른 설정 (교차검증 5겹, 그다음 {TIME} 학습):")
    print(pd.DataFrame(XGB_LOG).to_string())
    if any(r["멈춘 나무 수"] >= 2000 for r in XGB_LOG):
        print("  ※ 상한 2000 에 닿은 학습이 있다")
    print()
print(f"시점 검증({TIME}) 학습 모델의 굽힘점 (사람 수 기준):")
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
    r["교체 조건(둘 다 통과)"] = r["교차검증 통과"] and r[f"{TIME} 통과"]
    rows[cand] = r
print(pd.DataFrame(rows).T.to_string())

xgbs = [n for n in MODELS if n.startswith("D")]
if xgbs:
    print("\n━━ 확률 지표 차이 (XGBoost − A), 같은 사람 · 조사구 다시 뽑기 — 기록용, 낮을수록 좋음 ━━")
    print(pd.DataFrame({f"{short(c)} − A": {f"{ev} {mn}": ci(*boot_diff(ev, c, metric=mf))
                                             for ev in pred for mn, mf in MET[1:]} for c in xgbs}).T.to_string())
d1f, d1c = ([n for n in MODELS if n.startswith(k)] for k in ("D1F", "D1C"))
if d1f and d1c:
    print("\n━━ D1C − D1F (나무 수 선택 방식의 효과), 같은 사람 · 조사구 다시 뽑기 ━━")
    print(pd.DataFrame({ev: {mn: ci(*boot_diff(ev, d1c[0], d1f[0], mf)) for mn, mf in MET}
                        for ev in pred}).to_string())

for ev in pred:
    yy = y[idx[ev]]
    print(f"\n━━ 확률 구간별 ({ev}) — 보기용 ━━")
    for n, p in pred[ev].items():
        print(f"[{n}]")
        print(bands(p, yy).round(2).to_string())

if cal:
    yy = y[te23]
    print("\n━━ 절편 보정 — 2022 겹 밖 예측(조사구 5겹)으로 정한 δ ━━")
    print(pd.DataFrame({short(n): {"δ": c["delta"], "2022 겹밖 AUROC": roc_auc_score(y[tr22], c["o22"]),
                                   "2022 겹밖 평균 예측%": c["o22"].mean() * 100, "2022 실제%": y[tr22].mean() * 100}
                        for n, c in cal.items()}).T.round(4).to_string())
    print(f"\n━━ 2023 — 보정 전후 ({len(yy):,}명, 양성 {int(yy.sum()):,}명) ━━")
    t = {}
    for n, c in cal.items():
        t[f"{short(n)} 전"], t[f"{short(n)} 후"] = scores(c["before"], yy), scores(c["after"], yy)
    print(pd.DataFrame(t).T.round(4).to_string())
    gap = max(abs(roc_auc_score(yy, c["after"]) - roc_auc_score(yy, c["before"])) for c in cal.values())
    print(f"  보정 전후 AUROC 의 가장 큰 차이: {gap:.2e}")
    rows = {f"{short(n)} 후 − 전": {mn: ci(*boot(te23, c["after"], c["before"], mf)) for mn, mf in MET[1:]}
            for n, c in cal.items()}
    for n, c in cal.items():
        if n != "A 현행":
            rows[f"{short(n)} 후 − A 후"] = {mn: ci(*boot(te23, c["after"], cal["A 현행"]["after"], mf)) for mn, mf in MET}
    print("\n━━ 2023 차이, 같은 사람 · 조사구 다시 뽑기", BOOT, "번 (log loss·Brier 는 낮을수록 좋음) ━━")
    print(pd.DataFrame(rows).T.to_string())
    for n, c in cal.items():
        print(f"\n[{short(n)}] 2023 확률 구간별 — 보정 전 | 보정 후")
        print(pd.concat({"보정 전": bands(c["before"], yy), "보정 후": bands(c["after"], yy)}, axis=1).round(2).to_string())

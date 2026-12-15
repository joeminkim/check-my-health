"""탐색 — A 의 입력 11개에 가족의 다른 병력 4가지를 더하면 어떻게 바뀌나.

계획: docs/eval_plan_dev24.md "탐색 — 가족의 다른 병력 더하기" (돌리기 전에 커밋).
자료: 2022–23 + 2024년 학습 절반 (prep/data_dev24.py). 2024년 test 절반은 쓰지 않는다.
겹·시점 검증·구간 계산은 eda/05_candidates.py --dev24 와 같다 — A 값이 같게 나와야 한다.

실행: python3 eda/06_family_history.py
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prep"))
import data_dev24 as V   # noqa: E402
import features as F     # noqa: E402
import model as M        # noqa: E402

BOOT, SEED = 2000, 0

# 더하는 순서 — 계획에 적은 그대로
FAM = [("hp", "고혈압"), ("hl", "고지혈증"), ("ihd", "허혈성심장질환"), ("str", "뇌졸중")]
FAM_CATS = np.array([-1.0, 0.0, 1.0])            # 모름·없음·있음


def family_history(d, s):
    """당뇨 가족력과 같은 규칙: 하나라도 예 → 있음, 부·모 아니오이고 형제자매 아니오·외동 → 없음, 나머지 모름."""
    f1, f2, f3 = d[f"he_{s}fh1"], d[f"he_{s}fh2"], d[f"he_{s}fh3"]
    out = pd.Series(M.UNKNOWN, index=d.index)
    out[(f1 == 0) & (f2 == 0) & f3.isin([0, 8])] = 0.0
    out[(f1 == 1) | (f2 == 1) | (f3 == 1)] = 1.0
    return out


# ── 자료 (05_candidates.py --dev24 와 같은 순서·같은 제외) ───────────────────
ch, y = V.load_cohort()
y = np.asarray(y)
X = F.build(ch)
keep = X["bmi"].notna().values
X, ch, y = X[keep].reset_index(drop=True), ch[keep].reset_index(drop=True), y[keep]
if (len(X), int(y.sum())) != (11477, 1547):
    raise ValueError(f"{len(X)}명 · 양성 {int(y.sum())}명 — (11477, 1547) 이어야 한다")
Xp = M.prepare(X)
for s, _ in FAM:
    Xp[f"{s}_family"] = family_history(ch, s).values

year = ch.year.astype(int).values
psu = np.array([f"{a}_{b}" for a, b in zip(year, ch.psu.astype(str).values)])
strata = np.array([f"{a}_{b}" for a, b in zip(y, year)])
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xp, strata, psu))
trT, teT = np.where(year <= 2023)[0], np.where(year == 2024)[0]
TIME = "2022–23→2024 학습 절반"


def make(extra):
    """M.make 와 같은 로지스틱 + 가족 병력 범주."""
    kk = M.CAT + extra
    cats = [M.CATS[c] for c in M.CAT] + [FAM_CATS] * len(extra)
    pre = ColumnTransformer([("연속", StandardScaler(), M.CONT), ("이진", "passthrough", M.BIN),
                             ("범주", OneHotEncoder(categories=cats, handle_unknown="error"), kk)])
    return Pipeline([("준비", pre), ("모델", LogisticRegression(max_iter=2000))])


STEPS = {"A": []}
acc = []
for s, name in FAM:                                  # 누적
    acc = acc + [f"{s}_family"]
    STEPS[f"+{name}" if len(acc) == 1 else f"…+{name}"] = list(acc)
for s, name in FAM:                                  # 하나씩만
    STEPS[f"A+{name}만"] = [f"{s}_family"]

pred = {"교차검증": {}, TIME: {}}
for k, extra in STEPS.items():
    cols = M.ELEVEN + extra
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        oof[te] = make(extra).fit(Xp.iloc[tr][cols], y[tr]).predict_proba(Xp.iloc[te][cols])[:, 1]
    pred["교차검증"][k] = oof
    pred[TIME][k] = make(extra).fit(Xp.iloc[trT][cols], y[trT]).predict_proba(Xp.iloc[teT][cols])[:, 1]
idx = {"교차검증": np.arange(len(y)), TIME: teT}


def boot(ii0, p1, p0, metric):
    """05_candidates.py 의 boot 와 같다 — 연도 안에서 조사구를 다시 뽑는다."""
    yy = y[ii0]
    groups = {}
    for j, (yr, q) in enumerate(zip(year[ii0], psu[ii0])):
        groups.setdefault(yr, {}).setdefault(q, []).append(j)
    blocks = {yr: [np.array(g[q]) for q in sorted(g)] for yr, g in sorted(groups.items())}
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(BOOT):
        jj = np.concatenate([np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])
                             for bl in blocks.values()])
        d.append(metric(yy[jj], p1[jj]) - metric(yy[jj], p0[jj]))
    return metric(yy, p1) - metric(yy, p0), *np.percentile(d, [2.5, 97.5])


# ── 출력 ─────────────────────────────────────────────────────────────────────
pd.set_option("display.width", 220)
print(f"대상 {len(y):,}명 · 양성 {int(y.sum()):,}명\n")

print("━━ 가족 병력 분포 (개발 자료 전체) ━━")
dist = {name: Xp[f"{s}_family"].map({-1.0: "모름", 0.0: "없음", 1.0: "있음"}).value_counts() for s, name in FAM}
dist["당뇨(현행)"] = Xp["dm_family"].map({-1.0: "모름", 0.0: "없음", 1.0: "있음"}).value_counts()
print(pd.DataFrame(dist).T[["있음", "없음", "모름"]].to_string())

rows = {}
for k in STEPS:
    r = {}
    for ev in pred:
        yy, p, p0 = y[idx[ev]], pred[ev][k], pred[ev]["A"]
        r[f"{ev} AUROC"] = round(roc_auc_score(yy, p), 4)
        r[f"{ev} log loss"] = round(log_loss(yy, p), 4)
        if k != "A":
            for mn, mf in (("AUROC", roc_auc_score), ("log loss", log_loss)):
                d, lo, hi = boot(idx[ev], p, p0, mf)
                r[f"{ev} {mn} − A"] = f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    rows[k] = r
    print(f"  {k} 끝", flush=True)
res = pd.DataFrame(rows).T
for ev in pred:
    print(f"\n━━ {ev} ({len(idx[ev]):,}명) ━━")
    print(res[[c for c in res.columns if c.startswith(ev)]].fillna("").to_string())

# 오즈비 — 네 가지를 모두 더한 모델을 개발 자료 전체로 학습 (해석용)
full = STEPS[list(STEPS)[4]]
m = make(full).fit(Xp[M.ELEVEN + full], y)
names = m.named_steps["준비"].get_feature_names_out()
coef = pd.Series(m.named_steps["모델"].coef_[0], index=names)
print("\n━━ 오즈비 (있음 대 없음, 모름 대 없음) — 네 가지 모두 더한 모델, 개발 자료 전체 ━━")
for col, name in [("dm_family", "당뇨(현행)")] + [(f"{s}_family", n) for s, n in FAM]:
    b = {v: coef.get(f"범주__{col}_{v}", np.nan) for v in (-1.0, 0.0, 1.0)}
    print(f"  {name:10s} 있음 {np.exp(b[1.0] - b[0.0]):.2f} · 모름 {np.exp(b[-1.0] - b[0.0]):.2f}")

# 그림 — 누적 단계별 A 대비 차이
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
cum = list(STEPS)[1:5]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for ax, (mn, mf, better) in zip(axes, [("AUROC", roc_auc_score, "높을수록 좋음"), ("log loss", log_loss, "낮을수록 좋음")]):
    for j, (ev, col, mk) in enumerate([("교차검증", "#2471a3", "o"), (TIME, "#c0392b", "s")]):
        st = [boot(idx[ev], pred[ev][k], pred[ev]["A"], mf) for k in cum]
        xs = np.arange(len(cum)) + (j - 0.5) * 0.12
        ax.errorbar(xs, [s[0] for s in st], yerr=[[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]],
                    fmt=mk + "-", color=col, capsize=3, lw=1.6, ms=6, label=ev)
    ax.axhline(0, color="#777", lw=1)
    ax.set_xticks(range(len(cum)), [c.replace("…", "") for c in cum])
    ax.set_title(f"{mn} 차이 (단계 - A), {better}", fontsize=10)
    ax.grid(alpha=.3)
axes[0].legend(fontsize=9)
fig.suptitle("가족의 다른 병력을 왼쪽부터 차례로 누적해 더했을 때 — 95% 구간, 탐색", fontsize=12)
fig.tight_layout()
out = ROOT / "docs/eda_06_family_history.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\n저장: {out.relative_to(ROOT)}")

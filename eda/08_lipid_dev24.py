"""이상지질혈증 — 2024년 학습 절반을 더한 평가. **무엇을 볼지 돌리기 전에 적는다.**

당뇨가 `docs/eval_plan_dev24.md` 로 받은 것과 같은 두 가지를 지질에 한다.

  ① 시점 검증  2022–23년으로 학습한 모델을 **2024년 학습 절반**에 적용한다.
                묻는 것은 "학습에 없던 해에도 맞나". 2024년은 설문이 바뀐 해다.
  ② 교차검증    자료를 8,852명으로 늘려 다시 돌린다. 묻는 것은 "자료가 늘면 달라지나".

**AUC 를 해끼리 직접 견주지 않는다.** 2024년 사람과 2022–23년 사람은 구성이 달라서,
0.68 과 0.67 중 어느 쪽이 크냐로 "더 잘 맞는다" 를 말할 수 없다. 대신 보는 것은 둘이다.

  · **같은 2024년 사람 안에서** 세 모델을 견준다 (양성률만 / 나이+체질량지수 / 입력 9칸).
    같은 사람을 채점하므로 이 비교는 성립한다.
  · **보정** — 평균 예측확률과 실제 양성률이 얼마나 벌어지나. 해가 바뀌어 확률이
    통째로 틀어졌는지는 이쪽에서 드러난다.

기준선 둘은 07_lipid.py 와 같다. 양성률만(Brier 의 바닥)과 나이+체질량지수.
저장된 모델과 같은 모델인지도 확인한다 — 검산용 여섯 줄로 대조한다.

실행:  python3 eda/08_lipid_dev24.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prep"))
import data_lipid as L            # noqa: E402
import data_lipid_dev24 as W      # noqa: E402
import features as F              # noqa: E402
import model as M                 # noqa: E402
from model_lipid import NINE      # noqa: E402

SEED = 0
RUNS = [("양성률만", None), ("나이+체질량지수", M.BASE), ("입력 9칸", NINE)]


def prep(loader_cohort):
    """코호트를 받아 입력·정답·조사구를 돌려준다. 체질량지수 결측은 뺀다 — D-047."""
    ch, y = loader_cohort
    y = np.asarray(y)
    X = F.build(ch)
    keep = X["bmi"].notna().values
    X, ch, y = X[keep].reset_index(drop=True), ch[keep].reset_index(drop=True), y[keep]
    text = [v.decode() if isinstance(v, bytes) else str(v) for v in ch.psu.values]
    psu = np.array([f"{a}_{b}" for a, b in zip(ch.year.astype(int).values, text)])
    return X, y, psu, ch.year.astype(int).values


def fit(X, y, cols):
    """양성률만이면 None 을 돌려준다 — 예측은 학습 양성률 하나로 채운다."""
    return None if cols is None else M.make(cols).fit(M.prepare(X, cols), y)


def predict(pipe, X, cols, rate):
    return np.full(len(X), rate) if pipe is None else M.predict(pipe, X, cols)


def score(y, p):
    auc = roc_auc_score(y, p) if len(set(p)) > 1 else float("nan")
    return brier_score_loss(y, p), auc


# ── ① 시점 검증 — 2022–23 학습 → 2024년 학습 절반 채점 ─────────────────────
Xtr, ytr, _, _ = prep(L.load_cohort())
Xte, yte, psute, _ = prep(W.load_cohort())
only24 = np.array([p.startswith("2024_") for p in psute])
Xte, yte = Xte[only24].reset_index(drop=True), yte[only24]

print(f"학습  2022–23년 {len(Xtr):,}명 · 양성 {int(ytr.sum()):,}명 ({ytr.mean()*100:.1f}%)")
print(f"채점  2024년 학습 절반 {len(Xte):,}명 · 양성 {int(yte.sum()):,}명 ({yte.mean()*100:.1f}%)")

print(f"\n① 시점 검증 — 같은 2024년 사람을 세 모델이 채점한다")
print(f"{'':18}{'입력':>4}  {'Brier':>8}  {'AUC':>7}  {'평균예측':>8}  {'실제양성률':>9}")
kept = {}
for name, cols in RUNS:
    pipe = fit(Xtr, ytr, cols)
    p = predict(pipe, Xte, cols, ytr.mean())
    b, a = score(yte, p)
    kept[name] = p
    n_in = 0 if cols is None else len(cols)
    print(f"{name:18}{n_in:>4}  {b:>8.5f}  {a:>7.4f}  {p.mean()*100:>7.1f}%  {yte.mean()*100:>8.1f}%")

# 저장된 모델과 같은 모델인가 — 검산용 여섯 줄로 대조한다
saved = M.load_meta("lipid_risk_v1")
here = M.predict(fit(Xtr, ytr, NINE), M.check_rows(NINE), NINE)
off = M.verify_probabilities(here, saved["검산용 기대 확률"], len(here), 1e-9, "시점 검증")
print(f"\n저장된 lipid_risk_v1 과 같은 모델 — 검산용 여섯 줄 차이 {off:.1e}")

# ── ② 교차검증 — 자료를 8,852명으로 늘려 다시 ───────────────────────────────
Xall, yall, psuall, yearall = prep(W.load_cohort())
strata = np.array([f"{a}_{b}" for a, b in zip(yall, yearall)])
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
             .split(Xall, strata, psuall))

print(f"\n② 교차검증 — {len(Xall):,}명 (07_lipid.py 는 {len(Xtr):,}명이었다)")
print(f"{'':18}{'입력':>4}  {'Brier':>8}  {'AUC':>7}  {'평균예측':>8}")
for name, cols in RUNS:
    oof = np.zeros(len(Xall))
    for tr, te in folds:
        pipe = fit(Xall.iloc[tr], yall[tr], cols)
        oof[te] = predict(pipe, Xall.iloc[te], cols, yall[tr].mean())
    b, a = score(yall, oof)
    n_in = 0 if cols is None else len(cols)
    print(f"{name:18}{n_in:>4}  {b:>8.5f}  {a:>7.4f}  {oof.mean()*100:>7.1f}%")

print("\n2024년 test 절반은 읽지 않았다 — data_dev24 가 파일을 읽은 다음 줄에서 버린다.")

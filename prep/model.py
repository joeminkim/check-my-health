"""저장할 모델 — 전처리 규칙과 학습·저장·불러오기.

**전처리 규칙을 여기에 한 번만 적는다.** 노트북과 앱이 각자 적으면 어긋난다.
노트북 `eda/04_baseline.ipynb` 도 이 파일에서 가져다 쓴다.

세 가지 학습을 구별한다.
  · 교차검증    — 겹마다 다른 모델. **성적을 재는 절차**이고 모델은 버린다.
  · 2022 → 2023 — 절반만 본 모델. 연도 전이를 보는 용도다.
  · fit_full()  — **9,124명 전원.** 이것만 저장하고 앱이 쓴다.

fit_full 의 모델은 2022–2023년의 누구로도 채점할 수 없다 — 전원을 봤기 때문이다.
성적은 교차검증 값을 쓰고, 자료가 더 많으니 최소한 그만큼은 될 것으로 **가정**한다.

실행:  python3 prep/model.py          학습하고 models/ 에 저장한다
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import data as D                                              # noqa: E402
import features as F                                          # noqa: E402

HERE  = Path(__file__).resolve().parent.parent
STORE = HERE / "models"
NAME  = "dm_risk_v1"

# ── 입력 ────────────────────────────────────────────────────────────────────
CONT = ["age", "bmi"]
BIN  = ["sex", "htn_dx", "htn_med", "dyslip_dx", "dyslip_med"]
CAT  = ["smoking", "dm_family", "binge", "drink_week"]

ELEVEN = CONT + BIN + CAT          # 주 모델 — 앱 12칸
NINE   = [c for c in ELEVEN if c not in ("binge", "drink_week")]   # 비교 모델
BASE   = ["age", "bmi"]            # 기준선

AGE_CAP = 80                       # 원자료가 80에서 잘려 있다 — D-050

# 보기 목록을 **변수를 만든 규칙에서** 가져온다. 자료에서 뽑으면 평가에 쓸 자료까지
# 들여다보는 셈이고, 처음 보는 코드가 새 보기인지 잘못된 값인지 구별할 수 없다.
WEEK = [0.0, 0.5 / 30 * 7, 1.0 / 30 * 7, 3.0 / 30 * 7, 2.5, 5.5]
CATS = {
    "smoking":    np.array([-1.0, 0.0, 1.0, 2.0]),             # 모름·비흡연·과거·현재
    "dm_family":  np.array([-1.0, 0.0, 1.0]),                  # 모름·없음·있음
    "binge":      np.array([-1.0, 1.0, 2.0, 3.0, 4.0, 5.0]),   # 모름·전혀없음…거의매일
    "drink_week": np.array([-1.0] + WEEK),
}
UNKNOWN = -1.0


def make(cols=ELEVEN) -> Pipeline:
    """고른 입력만 받아 로지스틱까지 이어지는 한 덩어리."""
    blocks = []
    cc = [c for c in cols if c in CONT]
    bb = [c for c in cols if c in BIN]
    kk = [c for c in cols if c in CAT]
    if cc: blocks.append(("연속", StandardScaler(), cc))
    if bb: blocks.append(("이진", "passthrough", bb))
    if kk: blocks.append(("범주", OneHotEncoder(categories=[CATS[c] for c in kk],
                                                handle_unknown="error"), kk))
    return Pipeline([("준비", ColumnTransformer(blocks)),
                     ("모델", LogisticRegression(max_iter=2000))])


def prepare(df, cols=ELEVEN) -> pd.DataFrame:
    """범주형의 결측을 '모름'(-1)으로. 연속형은 건드리지 않는다 — 결측이 없다."""
    out = df[list(cols)].copy()
    for c in cols:
        if c in CAT:
            out[c] = out[c].fillna(UNKNOWN)
    return out


def cohort():
    """학습 표본 9,124명. 체질량지수가 빈 132명은 제외한다 — D-047."""
    ch, y = D.load_cohort()
    y = np.asarray(y)
    X = F.build(ch)
    keep = X["bmi"].notna().values
    X, y = X[keep].reset_index(drop=True), y[keep]
    assert len(X) == 9124 and int(y.sum()) == 1210, f"{len(X)}명 · 양성 {int(y.sum())}명"
    assert X.age.max() <= AGE_CAP, f"나이 최댓값 {X.age.max()} — 상한 {AGE_CAP} 가 틀렸다"
    for v in CONT + BIN:
        assert X[v].isna().sum() == 0, f"{v} 에 결측이 있다"
    for v, cs in CATS.items():
        extra = set(X[v].dropna().unique()) - set(cs)
        assert not extra, f"{v} 에 못 박은 보기 밖의 값: {sorted(extra)}"
    return X, y


def fit_full(cols=ELEVEN):
    X, y = cohort()
    return make(cols).fit(prepare(X, cols), y), X, y


def _git():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def save(name=NAME, cols=ELEVEN):
    import joblib
    STORE.mkdir(exist_ok=True)
    pipe, X, y = fit_full(cols)
    p = pipe.predict_proba(prepare(X, cols))[:, 1]

    jl = STORE / f"{name}.joblib"
    joblib.dump(pipe, jl)

    # 되읽어 같은 확률이 나오는지 바로 확인한다. 저장이 깨지면 여기서 걸린다.
    back = joblib.load(jl).predict_proba(prepare(X, cols))[:, 1]
    assert np.array_equal(p, back), "저장했다 되읽으니 확률이 달라졌다"

    meta = {
        "name": name,
        "만든 날": str(date.today()),
        "git": _git(),
        "학습한 사람": int(len(X)),
        "양성": int(y.sum()),
        "입력": list(cols),
        "나이 상한": AGE_CAP,
        "모름 값": UNKNOWN,
        "모델이 보는 열": int(pipe.named_steps["준비"].transform(prepare(X, cols)).shape[1]),
        "평균 예측확률": round(float(p.mean()), 6),
        "확률 합(검산용)": round(float(p.sum()), 4),
        "버전": {"sklearn": sklearn.__version__, "numpy": np.__version__,
                  "pandas": pd.__version__},
        "성적은 이 모델의 것이 아니다": (
            "전원을 보고 학습했으므로 2022-2023년의 누구로도 채점할 수 없다. "
            "교차검증 Brier 0.10409 는 같은 절차로 만든 모델들의 성적이다."),
    }
    (STORE / f"{name}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return pipe, meta


def load(name=NAME):
    import joblib
    return joblib.load(STORE / f"{name}.joblib"), \
           json.loads((STORE / f"{name}.json").read_text())


if __name__ == "__main__":
    pipe, meta = save()
    print(json.dumps(meta, ensure_ascii=False, indent=2))

"""고요산혈증 모델 — 요산 7.0 mg/dL 이상(남녀 공통)을 앱 입력 11개로 (prediction_targets.md 5절).

모델은 B3: 나이·BMI를 3차 스플라인(굽힘점 3개, 사람 수 기준)으로 넣은 로지스틱.
eda/05_candidates.py 의 spline(3) 과 같은 정의다 — 바꾸면 비교 결과가 이 모델의 것이 아니게 된다.
하이퍼파라미터는 조정하지 않는다 (C=1.0 기본값, 당뇨 모델 A 와 같다).

당뇨 모델(prep/model.py)의 전처리·검산·ONNX 함수를 그대로 쓰고, 대상·정답·파이프라인만 다르다.
prep/model.py 는 고치지 않는다.

    python3 prep/uric_model.py        2022–23년 전원으로 학습해 models/uric_risk_v1.{joblib,json,onnx} 저장
    python3 checks/check_uric_model.py
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import features as F                                          # noqa: E402
import model as M                                             # noqa: E402

NAME = "uric_risk_v1"
CUT = 7.0                 # 질병관리청: "고요산혈증은 혈중 요산 농도가 7.0 mg/dL 이상"
KNOTS = 3
WANT = (10640, 984)       # eda/10_uric_count.py 와 같은 대상
CODE = M.CODE + ["prep/uric_model.py"]


def cohort():
    """학습 표본: 2022–23년 19세 이상, 임신 아님, 요산 측정, 앱 입력 있음."""
    import data as D                      # 원자료를 읽는다. 학습·검산 전용 (2022–23만)

    d = D.load()
    d = d[(d.age >= 19) & d.he_dprg.isna() & d.he_uacid.notna()].reset_index(drop=True)
    X = F.build(d)
    keep = (X.bmi.notna() & X[M.BIN].notna().all(axis=1)).values
    X, d = X[keep].reset_index(drop=True), d[keep].reset_index(drop=True)
    y = (d.he_uacid >= CUT).astype(int).values
    if (len(X), int(y.sum())) != WANT:
        raise ValueError(f"{len(X)}명 · 양성 {int(y.sum())}명 — {WANT} 이어야 한다")
    if X.age.max() > M.AGE_CAP:
        raise ValueError(f"나이 최댓값 {X.age.max()} — 상한 {M.AGE_CAP}")
    if not (M.BMI_RANGE[0] <= X.bmi.min() and X.bmi.max() <= M.BMI_RANGE[1]):
        raise ValueError(f"체질량지수 {X.bmi.min():.2f}~{X.bmi.max():.2f} — {M.BMI_RANGE} 밖")
    for v, cs in M.CATS.items():
        extra = set(X[v].dropna().unique()) - set(cs)
        if extra:
            raise ValueError(f"{v} 에 보기 밖의 값: {sorted(extra)}")
    return X, y


def make():
    """B3. eda/05_candidates.py 의 spline(3) 과 같다."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer

    return Pipeline([
        ("준비", ColumnTransformer([
            ("곡선", SplineTransformer(n_knots=KNOTS, degree=3, knots="quantile",
                                     extrapolation="linear", include_bias=False), M.CONT),
            ("이진", "passthrough", M.BIN),
            ("범주", OneHotEncoder(categories=[M.CATS[c] for c in M.CAT],
                                  handle_unknown="error"), M.CAT)])),
        ("모델", LogisticRegression(max_iter=2000))])


def fit_full():
    X, y = cohort()
    return make().fit(M.prepare(X), y), X, y


def save():
    import hashlib
    import joblib

    M.STORE.mkdir(exist_ok=True)
    pipe, X, y = fit_full()
    p = M.predict(pipe, X, M.ELEVEN)
    jl = M.STORE / f"{NAME}.joblib"
    joblib.dump(pipe, jl)
    if not np.array_equal(p, M.predict(joblib.load(jl), X, M.ELEVEN)):
        raise ValueError("저장했다 되읽으니 확률이 달라졌다")

    st = pipe.named_steps["준비"].named_transformers_["곡선"]
    rows = M.check_rows()
    meta = {
        "name": NAME,
        "정답": f"혈중 요산(HE_Uacid) {CUT} mg/dL 이상, 남녀 공통 — 질병관리청 정의",
        "모델": f"B3 — 나이·BMI 3차 스플라인(굽힘점 {KNOTS}개) 로지스틱, C=1.0",
        "만든 날": str(date.today()),
        "저장할 때의 HEAD": M._git(),
        "학습 코드 해시": {f: hashlib.sha256((M.HERE / f).read_bytes()).hexdigest()[:12] for f in CODE},
        "학습한 사람": int(len(X)),
        "양성": int(y.sum()),
        "입력": list(M.ELEVEN),
        "굽힘점": {v: np.round(bs.t[st.degree:-st.degree], 4).tolist()
                   for v, bs in zip(M.CONT, st.bsplines_)},
        "나이 상한": M.AGE_CAP,
        "모름 값": M.UNKNOWN,
        "모델이 보는 열": int(pipe.named_steps["준비"].transform(M.prepare(X)).shape[1]),
        "평균 예측확률": round(float(p.mean()), 6),
        "검산용 입력": rows.to_dict("records"),
        "검산용 기대 확률": [round(float(v), 12) for v in M.predict(pipe, rows, M.ELEVEN)],
        "버전": {"sklearn": M._sklearn_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "성적은 이 모델의 것이 아니다": (
            "전원을 보고 학습했으므로 2022-2023년의 누구로도 채점할 수 없다. "
            "같은 입력·같은 전처리의 교차검증 값을 성적으로 쓴다 — "
            "python3 eda/05_candidates.py --uric B3 (prediction_targets.md 5절)."),
    }
    (M.STORE / f"{NAME}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return pipe, meta


def export_onnx():
    """**`save()` 안에서 부르지 않는다** — model_lipid.py 와 같은 모습이다.

    파일 셋(joblib·json·onnx)은 차례로 쓰이므로, 변환이 중간에 실패하면 앞의 둘은
    새것이고 onnx 만 옛것으로 남는다. `save()` 안에서 부르면 그 실패가 **조용히**
    끝나, 며칠 뒤 배포 검산에서야 드러난다. 밖으로 빼고 바로 아래에서 대조한다.
    """
    return M.export_onnx(NAME)


if __name__ == "__main__":
    _, meta = save()
    path, blob = export_onnx()

    # 내보낸 ONNX 가 저장된 기대 확률을 재현하는지 바로 본다. 여기서 안 보면
    # 어긋난 채로 배포까지 간다.
    got = M.onnx_predict(path, M.check_rows(M.ELEVEN), M.ELEVEN)
    off = M.verify_probabilities(got, meta["검산용 기대 확률"], len(got), 1e-6, NAME)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("검산용 입력",)},
                     ensure_ascii=False, indent=2))
    print(f"\nONNX {path.name} · {len(blob)/1024:.0f} KB · joblib 과 {off:.1e} 차이")

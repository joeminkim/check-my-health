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

import functools
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# **sklearn 과 data 는 최상위에서 import 하지 않는다.** 둘 다 학습에만 쓰인다.
#
#   sklearn — scipy 를 끌고 오면서 둘이 154 MB 다. 예측에는 한 줄도 안 쓰이는다.
#     sklearn 경로 270 MB vs ONNX 경로 197 MB. (둘 다 Vercel 의 Python 상한
#     500 MB 안에는 들어간다 — 들어가느냐가 아니라 **덜 가져가느냐**의 문제다.
#     cold start 와 버전 묶임이 걸려 있다.) 배포는 .onnx 와 onnxruntime 만
#     가져간다 — D-056.
#   data   — 원자료를 읽는 코드다. **배포에 갈 이유가 없고 가면 안 된다.**
#     함수 안으로 넣으면 배포된 코드가 그 경로에 닿을 수 없다.
#
# 그래서 이 모듈을 import 하는 비용은 numpy·pandas 뿐이다.

sys.path.insert(0, str(Path(__file__).parent))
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

AGE_CAP = 80

# 학습 표본이 실제로 본 체질량지수 범위. 관측값 12.46~47.96 을 바깥으로 반올림했다.
# 이 밖은 **오타가 아니라 모델이 본 적 없는 사람**이다 — 앱은 적용 대상 아님으로
# 막는다 (D-057). 자료가 바뀌면 아래 cohort() 의 assert 에서 걸린다.
BMI_RANGE = (12.4, 48.0)                       # 원자료가 80에서 잘려 있다 — D-050

# 보기 목록을 **변수를 만든 규칙에서** 가져온다. 자료에서 뽑으면 평가에 쓸 자료까지
# 들여다보는 셈이고, 처음 보는 코드가 새 보기인지 잘못된 값인지 구별할 수 없다.
WEEK = [0.0, 0.5 / 30 * 7, 1.0 / 30 * 7, 3.0 / 30 * 7, 2.5, 5.5]
CATS = {
    "smoking":    np.array([-1.0, 0.0, 1.0, 2.0]),             # 모름·비흡연·과거·현재
    "dm_family":  np.array([-1.0, 0.0, 1.0]),                  # 모름·없음·있음
    "binge":      np.array([-1.0, 1.0, 2.0, 3.0, 4.0, 5.0]),   # 모름·전혀없음…거의매일
    # 원자료 코드 1~6. 8(비해당)은 1 로 묶인다. 주당 일수로 환산하지 않는다 — D-052
    "drink_week": np.array([-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
}
UNKNOWN = -1.0


def check_rows(cols=ELEVEN) -> pd.DataFrame:
    """검산용 표준 입력 여섯 줄. **자료에서 뽑지 않고 보기 목록에서 만든다** —
    실제 사람이 아니므로 메타데이터에 그대로 적어 공개할 수 있다.

    경계를 일부러 밟는다. 나이 상한 80, 모름(-1) 전부, 음주·폭음 빈도의 양 끝.
    """
    rows = [
        # age  bmi  sex htn_dx htn_med dys_dx dys_med smoking dm_family binge drink_week
        (19,  12.5, 1, 0, 0, 0, 0,  0.0,  0.0, 1.0, 1.0),   # 가장 어리고 마른·술 안 마심
        (80,  48.0, 2, 1, 1, 1, 1,  2.0,  1.0, 5.0, 6.0),   # 나이 상한·가장 뚱뚱·주 4회 이상
        (50,  24.0, 1, 0, 0, 0, 0, -1.0, -1.0, -1.0, -1.0), # 모름 전부
        (35,  22.0, 2, 1, 0, 0, 0,  1.0,  0.0, 2.0, 2.0),   # 월 1회 미만
        (65,  27.5, 1, 0, 0, 1, 1,  2.0,  1.0, 3.0, 4.0),   # 월 2~4회
        (45,  30.0, 2, 0, 0, 0, 0,  0.0, -1.0, 4.0, 5.0),   # 주 2~3회
    ]
    df = pd.DataFrame(rows, columns=ELEVEN)
    for v, cs in CATS.items():                       # 못 박은 보기 안인지 확인한다
        extra = set(df[v]) - set(cs)
        assert not extra, f"검산용 입력의 {v} 가 보기 밖이다: {sorted(extra)}"
    return df[list(cols)]


def make(cols=ELEVEN) -> Pipeline:
    """고른 입력만 받아 로지스틱까지 이어지는 한 덩어리. **학습 전용이다.**"""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
    import data as D                      # 원자료를 읽는다. 학습·검산 전용

    ch, y = D.load_cohort()
    y = np.asarray(y)
    X = F.build(ch)
    keep = X["bmi"].notna().values
    X, y = X[keep].reset_index(drop=True), y[keep]
    if (len(X), int(y.sum())) != (9124, 1210):          # assert 는 python -O 가 지운다
        raise RuntimeError(f"{len(X)}명 · 양성 {int(y.sum())}명 — "
                           f"9,124명 · 양성 1,210명 이어야 한다")
    check_inputs(X)
    return X, y


def check_inputs(X) -> None:
    """`features.build()` 의 결과가 못 박은 범위·보기 안인지 본다. **타깃과 무관하다** —
    어느 질환의 코호트든 같은 열을 같은 규칙으로 만들기 때문에 여기서 함께 확인한다.

    `assert` 를 쓰지 않는다 — `python -O` 가 assert 를 지워 검산이 통째로 사라진다.
    """
    if X.age.max() > AGE_CAP:
        raise ValueError(f"나이 최댓값 {X.age.max()} — 상한 {AGE_CAP} 가 틀렸다")
    if not (BMI_RANGE[0] <= X.bmi.min() and X.bmi.max() <= BMI_RANGE[1]):
        raise ValueError(f"체질량지수 {X.bmi.min():.2f}~{X.bmi.max():.2f} — "
                         f"못 박은 {BMI_RANGE} 밖이다")
    for v in CONT + BIN:
        if X[v].isna().sum():
            raise ValueError(f"{v} 에 결측이 {int(X[v].isna().sum())}개 있다")
    for v, cs in CATS.items():
        extra = set(X[v].dropna().unique()) - set(cs)
        if extra:
            raise ValueError(f"{v} 에 못 박은 보기 밖의 값: {sorted(extra)}")


def fit_full(cols=ELEVEN, cohort_fn=cohort):
    X, y = cohort_fn()
    pipe = make(cols).fit(prepare(X, cols), y)
    return pipe, X, y


# 모델을 결정하는 파일 셋. 이 셋이 같으면 같은 모델이 나온다.
# **타깃이 바뀌면 이 셋도 바뀐다** — 정답을 만드는 파일이 달라지기 때문이다.
# 그래서 save() 가 인자로 받는다. 기본값은 당뇨.
CODE = ["prep/data.py", "prep/features.py", "prep/model.py"]
SCORES_AT = "eda/04_baseline.ipynb"          # 교차검증 성적이 적힌 곳


def _git():
    """저장할 때의 HEAD. **학습 코드가 이 커밋에 들어 있다는 뜻은 아니다** —
    저장이 커밋보다 먼저이면 코드 없는 커밋을 가리킨다. 그래서 아래 해시를 함께 적는다."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _sklearn_version():
    """sklearn 이 없으면 '없음'. 배포 환경에는 일부러 없다."""
    try:
        import sklearn
        return sklearn.__version__
    except ImportError:
        return "없음"


def _code_hash(code=CODE):
    """학습 코드의 내용 해시. 커밋 순서와 무관하게 '무엇으로 만들었나'를 가리킨다."""
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:12] for f in code}


def save(name=NAME, cols=ELEVEN, cohort_fn=cohort, code=CODE, scores_at=SCORES_AT):
    import joblib
    STORE.mkdir(exist_ok=True)
    pipe, X, y = fit_full(cols, cohort_fn)
    p = pipe.predict_proba(prepare(X, cols))[:, 1]

    jl = STORE / f"{name}.joblib"
    joblib.dump(pipe, jl)

    # 되읽어 같은 확률이 나오는지 바로 확인한다. 저장이 깨지면 여기서 걸린다.
    back = joblib.load(jl).predict_proba(prepare(X, cols))[:, 1]
    assert np.array_equal(p, back), "저장했다 되읽으니 확률이 달라졌다"

    meta = {
        "name": name,
        "만든 날": str(date.today()),
        "저장할 때의 HEAD": _git(),
        "학습 코드 해시": _code_hash(code),
        "학습한 사람": int(len(X)),
        "양성": int(y.sum()),
        "입력": list(cols),
        "나이 상한": AGE_CAP,
        "모름 값": UNKNOWN,
        "모델이 보는 열": int(pipe.named_steps["준비"].transform(prepare(X, cols)).shape[1]),
        "평균 예측확률": round(float(p.mean()), 6),
        "확률 합": round(float(p.sum()), 4),
        "확률 합이란": ("절편을 포함한 **벌점 없는** 최대우도에서는 예측확률의 합이 실제 "
                        f"양성 수와 같아진다. 우리는 L2 벌점(C=1.0)을 쓰므로 양성 {int(y.sum())}명과 "
                        "정확히 같지는 않다 — 벌점과 수렴 허용오차 때문에 ±0.3 안에서 어긋난다. "
                        "합이 같아도 사람별 확률은 다를 수 있으므로 재현 판정에는 쓰지 않는다. "
                        "재현 판정은 '검산용 기대 확률' 로 한다."),
        "검산용 입력": check_rows(cols).to_dict("records"),
        "검산용 기대 확률": [round(float(v), 12)
                              for v in predict(pipe, check_rows(cols), cols)],
        "버전": {"sklearn": _sklearn_version(), "numpy": np.__version__,
                  "pandas": pd.__version__},
        "성적은 이 모델의 것이 아니다": (
            "전원을 보고 학습했으므로 2022-2023년의 누구로도 채점할 수 없다. "
            "같은 입력·같은 전처리로 돌린 교차검증 값을 성적으로 쓴다 — "
            f"숫자는 {scores_at} 에 있다."),
    }
    (STORE / f"{name}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return pipe, meta


def verify_probabilities(got, want, n_expected, tol, where=""):
    """저장 당시의 확률과 지금의 확률을 대조한다. 어긋나면 ValueError.

    **같은지 묻기 전에 셋을 먼저 본다.** 셋을 빠뜨리면 통과할 수 없는 검산이 아니라
    **실패할 수 없는 검산**이 된다 — D-049 §6.

      1. 개수가 맞나. 한 줄만 남겨 두면 "한 줄이 맞다" 만 확인하게 된다.
      2. 모두 유한한가. NaN 이 섞이면 `abs(got-want).max()` 가 NaN 이 되고
         **`NaN >= tol` 은 False** 라서 통과한다. "틀리면 멈춘다" 가
         "모르면 통과한다" 로 뒤집힌다.
      3. 그 다음에 허용 오차.

    `assert` 를 쓰지 않는다 — `python -O` 가 assert 를 지워 검산이 통째로 사라진다.
    """
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    tag = f"{where} " if where else ""
    if not (got.size == want.size == n_expected):
        raise ValueError(f"{tag}검산용 확률 개수가 {got.size}·{want.size} 다 — "
                         f"{n_expected} 이어야 한다")
    for nm, v in (("지금 계산한", got), ("저장된 기대", want)):
        if not np.isfinite(v).all():
            raise ValueError(f"{tag}{nm} 확률에 유한하지 않은 값이 있다 "
                             f"({v[~np.isfinite(v)].tolist()[:3]})")
    off = float(np.abs(got - want).max())
    if off >= tol:
        raise ValueError(f"{tag}확률이 {off:.3e} 어긋난다 (허용 {tol:.0e})")
    return off


def load_meta(name=NAME):
    """메타데이터만 읽는다. **모델 객체를 만들지 않는다.**

    `load()` 는 `.joblib` 을 되살리므로 sklearn 이 필요하다. 배포에는 sklearn 이
    없으므로, 버전·입력 목록·검산용 기대 확률만 필요한 쪽은 이 함수를 쓴다.
    """
    return json.loads((STORE / f"{name}.json").read_text())


def export_onnx(name=NAME, cols=None):
    """저장된 파이프라인을 ONNX 로 내보낸다 — **빌드 단계다.**

    배포에 가는 것은 `.onnx` 파일과 `onnxruntime` 뿐이고, 변환기(`skl2onnx`)는
    개발 환경에만 있다. 그래서 sklearn 버전이 배포 환경의 파이썬 버전을 묶지 않는다.

    **바이트가 재현되지 않는다.** skl2onnx 가 그래프 이름에 UUID 를 심어서, 같은
    모델을 두 번 내보내면 32자가 다르다. 그러므로 **해시로 재현을 판정하지 않는다** —
    `models/*.json` 의 검산용 기대 확률로 판정한다. 확률 합을 재현 판정에 쓰지 않는
    것과 같은 이유다.

    ColumnTransformer 가 열을 **이름으로** 고르므로 입력도 열마다 하나씩 준다.
    한 덩어리 행렬로 주면 `Unable to find column name 'age' among names ['X']` 로 멈춘다.
    """
    import joblib
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    pipe, meta = load(name)
    cols = meta["입력"] if cols is None else list(cols)
    onx = convert_sklearn(
        pipe, initial_types=[(c, FloatTensorType([None, 1])) for c in cols],
        options={id(pipe.named_steps["모델"]): {"zipmap": False}})
    blob = onx.SerializeToString()
    (STORE / f"{name}.onnx").write_bytes(blob)
    return STORE / f"{name}.onnx", blob


@functools.lru_cache(maxsize=4)
def _session(path, mtime):
    """ONNX 세션. **파일마다 한 번만 만든다.**

    매 요청마다 만들면 요청당 1.1ms 를 버린다(실측). 작지만 이유가 없다.
    `mtime` 을 키에 넣는 이유 — 파일이 바뀌면 캐시가 낡는다. 개발 중에
    다시 내보내고 옛 세션으로 재는 일을 막는다.
    """
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def onnx_predict(path, df, cols):
    """ONNX 파일로 예측한다. **sklearn 을 쓰지 않는다.** 배포가 쓰는 경로다."""
    path = Path(path)
    sess = _session(str(path), path.stat().st_mtime_ns)
    d = prepare(df, cols)
    return sess.run(None, {c: d[[c]].to_numpy(np.float32) for c in cols})[1][:, 1]


def load(name=NAME, verify=True):
    """불러오고 **검산한다.** 자료가 없는 곳(앱)에서도 되도록 표준 입력을 쓴다.

    라이브러리 버전이 달라지면 같은 파일이 다르게 되읽힐 수 있다. 저장할 때
    적어 둔 여섯 줄의 기대 확률과 대조하면 자료 없이도 그것을 잡는다.
    """
    import joblib
    pipe = joblib.load(STORE / f"{name}.joblib")
    meta = json.loads((STORE / f"{name}.json").read_text())
    if verify:
        # assert 를 쓰지 않는다. python -O 는 assert 를 지워 검산이 통째로 사라진다.
        for k in ("검산용 입력", "검산용 기대 확률"):
            if k not in meta:
                raise ValueError(f"{name}.json 에 '{k}' 가 없다 — 검산할 수 없다")
        rows = meta["검산용 입력"]
        n = len(check_rows(meta["입력"]))
        if len(rows) != n:
            raise ValueError(f"{name}.json 의 검산용 입력이 {len(rows)}줄이다 — {n}줄이어야 한다")
        try:
            verify_probabilities(predict(pipe, pd.DataFrame(rows), meta["입력"]),
                                 meta["검산용 기대 확률"], n, 1e-9, name)
        except ValueError as e:
            raise ValueError(
                f"{e}  ·  저장: {meta['버전']} · 지금: sklearn {_sklearn_version()}, "
                f"numpy {np.__version__}, pandas {pd.__version__}") from None
    return pipe, meta


def predict(pipe, df, cols=None):
    """**예측은 이 함수로만 한다.** `pipe.predict_proba(df)` 를 직접 부르면 안 된다.

    `features.build()` 의 결과에는 범주형 결측이 NaN 으로 남아 있고, 인코더는
    보기를 못 박아 두었으므로 NaN 을 만나면 멈춘다
    (`ValueError: Found unknown categories [nan]`). `prepare()` 가 NaN 을 '모름'(-1)
    으로 바꾼 뒤에야 예측이 된다. 그 두 단계를 떼어 쓰면 어디선가 빠뜨린다.
    """
    cols = list(pipe.named_steps["준비"].feature_names_in_) if cols is None else list(cols)
    return pipe.predict_proba(prepare(df, cols))[:, 1]


if __name__ == "__main__":
    pipe, meta = save()
    # **저장했으면 바로 내보내고 대조한다** — model_lipid.py·uric_model.py 와 같다.
    # 전에는 `save()` 만 하고 끝나서, 돌리고 나면 joblib·json 은 새것인데 onnx 는
    # 옛것으로 남았다. 실패했을 때가 아니라 **성공했을 때** 어긋나는 쪽이었다.
    path, blob = export_onnx()
    got = onnx_predict(path, check_rows(), ELEVEN)
    off = verify_probabilities(got, meta["검산용 기대 확률"], len(got), 1e-6, NAME)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\nONNX {path.name} · {len(blob)/1024:.0f} KB · joblib 과 {off:.1e} 차이")

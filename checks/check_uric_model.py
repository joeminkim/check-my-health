"""고요산혈증 모델(models/uric_risk_v1.*) 검산. 커밋된 파일을 검사한다 — 새로 만들어 덮어쓰지 않는다.

    python3 checks/check_uric_model.py      (python3 -O 로도 같아야 한다)
"""
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prep"))
warnings.filterwarnings("ignore")

import model as M        # noqa: E402
import uric_model as U   # noqa: E402

ok = 0


def check(label, cond, detail=""):
    global ok
    print(f"  {'✅' if cond else '❌'}  {label}{('  — ' + detail) if detail else ''}")
    if not cond:
        raise SystemExit(f"\n실패: {label}")
    ok += 1


OUT = M.STORE / f"{U.NAME}.onnx"
pipe, meta = M.load(U.NAME)                       # 검산용 6줄 대조까지 한다 (1e-9)
cols = meta["입력"]
check("저장된 모델을 읽고 검산용 6줄이 맞다", True, f"{meta['모델']}")
check("입력이 당뇨 앱과 같은 11개", cols == M.ELEVEN)

# 1. 학습 표본과 다시 학습한 모델이 같은가
X, y = U.cohort()
check("학습 표본", (len(X), int(y.sum())) == U.WANT == (meta["학습한 사람"], meta["양성"]),
      f"{len(X):,}명 · 양성 {int(y.sum()):,}명")
a = M.predict(pipe, X, cols)
re = M.predict(U.make().fit(M.prepare(X), y), X, cols)
check("지금 다시 학습해도 같은 확률", np.abs(a - re).max() < 1e-9, f"최대 차이 {np.abs(a - re).max():.2e}")

# 2. ONNX 가 sklearn 과 같은가 (배포는 ONNX 만 쓴다)
check("ONNX 파일이 있다", OUT.exists())
b = M.onnx_predict(OUT, X, cols)
check("10,640명 확률이 ONNX 와 같다", np.abs(a - b).max() < 1e-6, f"최대 차이 {np.abs(a - b).max():.2e}")
want = np.array(meta["검산용 기대 확률"])
got = M.onnx_predict(OUT, pd.DataFrame(meta["검산용 입력"]), cols)
check("검산용 6줄이 ONNX 에서도 같다", np.abs(got - want).max() < 1e-6, f"최대 차이 {np.abs(got - want).max():.2e}")

# 3. 학습 범위 끝 (나이 19·80, BMI 12.4·48.0) — 스플라인이 선형으로 이어지는 자리
edge = M.check_rows(cols).iloc[[0, 0, 0, 0]].reset_index(drop=True)
edge["age"], edge["bmi"] = [19, 80, 19, 80], [M.BMI_RANGE[0], M.BMI_RANGE[0], M.BMI_RANGE[1], M.BMI_RANGE[1]]
pe, po = M.predict(pipe, edge, cols), M.onnx_predict(OUT, edge, cols)
check("범위 끝에서 확률이 0~1 사이이고 ONNX 와 같다",
      bool(np.all((pe > 0) & (pe < 1))) and np.abs(pe - po).max() < 1e-6,
      f"{np.round(pe, 4).tolist()}")

# 4. 보기 밖 값에서 멈추나 — ONNX 의 원핫은 모르는 값을 조용히 0 으로 채울 수 있다
bad = M.check_rows(cols).copy()
bad.loc[0, "drink_week"] = 7.0
for nm, f in (("sklearn", lambda: M.predict(pipe, bad, cols)), ("ONNX", lambda: M.onnx_predict(OUT, bad, cols))):
    try:
        f()
        blocked = False
    except Exception:
        blocked = True
    check(f"{nm}: 보기 밖 값에서 멈춘다", blocked)

# 5. 당뇨 모델 파일은 그대로인가
dm_pipe, dm_meta = M.load()
check("당뇨 모델(dm_risk_v1)은 그대로 읽히고 검산된다", dm_meta["학습한 사람"] == 9124)

print(f"\n{ok}/{ok} 통과")

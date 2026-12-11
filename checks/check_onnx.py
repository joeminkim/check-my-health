"""저장한 모델을 ONNX 로 내보내고, 내보낸 파일이 원본과 같은지 확인한다.

왜 ONNX 인가 — sklearn 은 **버전이 다르면 모델을 못 읽는다.** 1.2.2 로 저장한
파일을 1.9.1 에서 열면 `AttributeError: 'str' object has no attribute 'transform'`
으로 터졌다(거부가 아니라 터진다). ONNX 파일은 sklearn 도 파이썬도 안 따지므로
서버·브라우저 어디서든 같은 파일을 돌릴 수 있다.

검산한 파일을 그대로 배포하는 구조다 — 재구현이 없으므로 재구현이 어긋날 위험도 없다.

    python3 checks/check_onnx.py
"""
import sys, json, warnings, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prep"))
warnings.filterwarnings("ignore")

import model as M

ok = 0
def check(label, cond, detail=""):
    global ok
    print(f"  {'✅' if cond else '❌'}  {label}{('  — ' + detail) if detail else ''}")
    if not cond:
        raise SystemExit(f"\n실패: {label}")
    ok += 1

OUT = ROOT / "models" / "dm_risk_v1.onnx"

# ── 내보내기 ───────────────────────────────────────────────────────────
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

pipe, meta = M.load()
cols = meta["입력"]
# ColumnTransformer 가 열을 이름으로 고르므로 입력도 열마다 하나씩 준다
onx = convert_sklearn(pipe, initial_types=[(c, FloatTensorType([None, 1])) for c in cols],
                      options={id(pipe.named_steps["모델"]): {"zipmap": False}})
blob = onx.SerializeToString()
OUT.write_bytes(blob)
check("ONNX 로 내보냈다", len(blob) > 0, f"{len(blob):,} bytes")

import onnxruntime as ort
sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])

def run(df):
    """ONNX 로 예측한다. **sklearn 을 쓰지 않는다.**"""
    d = M.prepare(df, cols)
    feed = {c: d[[c]].to_numpy(np.float32) for c in cols}
    return sess.run(None, feed)[1][:, 1]

# ── 1. 학습한 9,124명 전원 대조 ────────────────────────────────────────
X, y = M.cohort()
a = M.predict(pipe, X, cols)            # sklearn
b = run(X)                              # onnxruntime
check("학습 표본", len(X) == 9124 and int(y.sum()) == 1210, f"{len(X):,}명")
check("9,124명 확률이 같다", np.abs(a - b).max() < 1e-6,
      f"최대 차이 {np.abs(a - b).max():.2e}  (float32 로 계산하므로 1e-6 까지 본다)")

# ── 2. 골든 벡터 — 메타데이터에 적힌 기대값과 대조 ──────────────────────
want = np.array(meta["검산용 기대 확률"])
got = run(pd.DataFrame(meta["검산용 입력"]))
check("검산용 6줄이 기대값과 같다", np.abs(got - want).max() < 1e-6,
      f"최대 차이 {np.abs(got - want).max():.2e}")

# ── 3. 보기 밖 값에서 여전히 막히나 — 이게 가장 중요하다 ────────────────
# sklearn 쪽은 handle_unknown="error" 로 일부러 멈추게 해뒀다. 변환 뒤에도
# 멈춰야 한다. ONNX 의 OneHotEncoder 는 모르는 값을 0 으로 채우는 동작이 있어서,
# 변환 과정에서 "멈춤" 이 "조용한 통과" 로 바뀔 수 있다.
bad = M.check_rows(cols).copy()
bad.loc[0, "drink_week"] = 7.0          # 보기는 -1,1~6 뿐이다

try:
    M.predict(pipe, bad, cols)
    sk_blocked = False
except Exception:
    sk_blocked = True
check("sklearn 은 보기 밖 값에서 멈춘다", sk_blocked)

try:
    run(bad)
    onnx_blocked, why = False, "확률을 돌려줬다 — 조용히 통과했다"
except Exception as e:
    onnx_blocked, why = True, str(e).split("Status Message:")[-1].strip()[:60]
check("ONNX 도 보기 밖 값에서 멈춘다", onnx_blocked, why)

# ── 4. 파일만으로 도나 (sklearn 객체 없이) ─────────────────────────────
s2 = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
rows = M.check_rows(cols)
d = M.prepare(rows, cols)
c = s2.run(None, {k: d[[k]].to_numpy(np.float32) for k in cols})[1][:, 1]
check("새로 읽은 파일도 같은 확률", np.abs(c - want).max() < 1e-6,
      f"최대 차이 {np.abs(c - want).max():.2e}")

print(f"\n{ok}/{ok} 통과")
print(f"\nONNX {len(blob):,} bytes  ·  joblib {(ROOT/'models/dm_risk_v1.joblib').stat().st_size:,} bytes")

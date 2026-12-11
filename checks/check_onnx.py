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

# **커밋된 파일을 검사한다. 새로 만들어 검사하지 않는다.** 검산이 검사 대상을
# 덮어쓰면 "지금 내보낸 것이 맞다" 만 확인하게 되고, 저장소에 들어 있는 파일이
# 낡았거나 깨졌어도 드러나지 않는다.
pipe, meta = M.load()
cols = meta["입력"]
check("커밋된 ONNX 파일이 있다", OUT.exists(), f"{OUT.stat().st_size:,} bytes" if OUT.exists() else
      "없다 — python3 -c 'import sys;sys.path.insert(0,\"prep\");import model;model.export_onnx()'")

run = lambda df: M.onnx_predict(OUT, df, cols)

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

# ── 4. 지금 내보내도 같은 확률이 나오나 ────────────────────────────────
# **바이트는 비교하지 않는다.** skl2onnx 가 그래프 이름에 UUID 를 심어서 같은
# 모델을 두 번 내보내면 32자가 다르다. 재현 판정은 확률로 한다 — 저장 모델의
# 확률 합을 재현 판정에 쓰지 않는 것과 같은 이유다.
import tempfile, shutil
with tempfile.TemporaryDirectory() as tmp:
    keep = pathlib.Path(tmp) / "committed.onnx"
    shutil.copy(OUT, keep)                    # 커밋된 파일을 비켜 둔다
    try:
        _, blob = M.export_onnx()
        fresh = M.onnx_predict(OUT, M.check_rows(cols), cols)
    finally:
        shutil.copy(keep, OUT)                # 반드시 되돌린다
same_bytes = keep.read_bytes() == OUT.read_bytes() if keep.exists() else None
check("지금 내보낸 파일도 같은 확률", np.abs(fresh - want).max() < 1e-6,
      f"최대 차이 {np.abs(fresh - want).max():.2e}")
check("커밋된 파일이 그대로 남았다", np.abs(run(pd.DataFrame(meta["검산용 입력"])) - want).max() < 1e-6)

print(f"\n{ok}/{ok} 통과")
print(f"\nONNX {OUT.stat().st_size:,} bytes  ·  "
      f"joblib {(ROOT/'models/dm_risk_v1.joblib').stat().st_size:,} bytes")
print("바이트는 재현되지 않는다 (skl2onnx 가 UUID 를 심는다). 재현 판정은 확률로 한다.")

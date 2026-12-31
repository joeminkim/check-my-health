"""음주 빈도를 주당 일수(실수) 대신 원자료 코드(정수)로 써도 모델이 같은지 확인한다.

원핫 인코딩은 보기의 '정체'만 쓰고 숫자의 크기를 쓰지 않는다. 그러므로 두 표기가
같은 사람을 같은 칸에 넣는다면 모델도 확률도 같아야 한다. 같다면 실수 범주를
버릴 수 있고, 그러면 두 가지가 함께 사라진다 —
  (ㄱ) 표에 적은 반올림값 0.117 을 기대값으로 쓰면 인코더가 거부하는 문제
  (ㄴ) skl2onnx 가 실수 범주를 받지 않아 ONNX 변환이 막히는 문제

    python3 checks/check_drink_recode.py
"""
import sys, warnings, pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "prep"))
warnings.filterwarnings("ignore")

import data as D, features as F, model as M

ok = 0
def check(label, cond, detail=""):
    global ok
    print(f"  {'✅' if cond else '❌'}  {label}{('  — ' + detail) if detail else ''}")
    if not cond:
        raise SystemExit(f"\n실패: {label}")
    ok += 1

ch, y = D.load_cohort()
y = np.asarray(y)
X = F.build(ch)
keep = X["bmi"].notna().values
X, y, ch = X[keep].reset_index(drop=True), y[keep], ch[keep].reset_index(drop=True)
check("학습 표본", len(X) == 9124 and int(y.sum()) == 1210, f"{len(X):,}명 · 양성 {int(y.sum()):,}명")

# **build() 에서 꺼내지 않는다.** build() 는 둘 중 하나만 내놓으므로, 그걸 쓰면
# 바꾼 뒤에 두 열이 같아져서 아무것도 검증하지 못하는 검산이 된다 — D-049 §6.
days = F.drink_days_per_week(ch)         # 실수 표기 — 주당 일수 (Lee 점수가 쓴다)
code = F.drink_frequency(ch)             # 정수 표기 — 원자료 코드 (모델이 쓴다)
assert days.dtype == float and set(days.dropna()) & set(M.WEEK), "실수 표기를 못 가져왔다"

# ── 1. 두 표기가 같은 사람을 같은 칸에 넣나 ─────────────────────────────
pairs = set(zip(days.fillna(-99), code.fillna(-99)))
check("결측 위치가 같다", days.isna().equals(code.isna()),
      f"결측 {int(days.isna().sum())}명")
check("실수 한 값에 정수 한 값만 대응한다", len(pairs) == days.nunique(dropna=False),
      f"짝 {len(pairs)}가지")
check("원핫 열 순서가 같다",
      [c for _, c in sorted(pairs)] == sorted(c for _, c in pairs),
      f"{[ (round(d,4), int(c)) for d, c in sorted(pairs) ]}")

# 직접 적은 목록이 아니라 **모델이 쓰는 보기**와 자료에서 나온 값을 본다.
보기, 값 = set(M.CATS["drink_week"]), set(code.dropna())
check("정수 표기에는 실수 범주가 없다",
      len(값) == 6 and 값 | {M.UNKNOWN} == 보기 and all(float(v).is_integer() for v in 보기),
      f"모델 보기 {sorted(map(float, 보기))}")

# ── 2. 두 표기로 각각 학습해 확률을 대조 ────────────────────────────────
def fit_with(col, cats):
    saved = M.CATS["drink_week"]
    M.CATS["drink_week"] = np.array(cats)
    try:
        Z = X.copy()
        Z["drink_week"] = col
        pipe = M.make(M.ELEVEN).fit(M.prepare(Z, M.ELEVEN), y)
        return pipe, M.predict(pipe, Z, M.ELEVEN)
    finally:
        M.CATS["drink_week"] = saved

pa, proba_days = fit_with(days, [-1.0] + M.WEEK)
pb, proba_code = fit_with(code, M.CATS["drink_week"])

diff = np.abs(proba_days - proba_code).max()
check("9,124명 확률이 같다", diff < 1e-12, f"최대 차이 {diff:.3e}")
check("계수가 같다",
      np.abs(pa.named_steps["모델"].coef_ - pb.named_steps["모델"].coef_).max() < 1e-10,
      f"최대 차이 {np.abs(pa.named_steps['모델'].coef_ - pb.named_steps['모델'].coef_).max():.3e}")

# ── 3. 실수 표기를 버린 이유가 여전히 맞나 ────────────────────────────────────
check("실수 표기에는 반올림이 위험한 값이 있다",
      any(round(v, 3) != v for v in M.WEEK),
      f"{[v for v in M.WEEK if round(v,3) != v]}")

print(f"\n{ok}/{ok} 통과")

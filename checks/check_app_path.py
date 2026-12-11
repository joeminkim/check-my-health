"""앱 경로와 자료 경로가 같은 모델 입력을 만드는지 확인한다.

학습 표본 9,124명의 **원자료 응답을 명세대로 "앱 답"으로 되돌린 뒤** 앱 변환을
통과시켜, 나온 11개 입력이 `features.build()` 의 값과 전원 같은지 본다.
NaN 과 -1 의 표기 차이에 걸리지 않도록 **양쪽에 같은 `prepare()` 를 적용한 뒤** 비교한다.

되돌리기 규칙은 추측이 아니다. 학습 표본의 실제 조합이 아래와 같아 유일하게 결정된다.
    bs1_1=3 ↔ bs3_1=8  ·  bs1_1=9 ↔ bs3_1=9
    di*_dg=0 ↔ di*_2=8 ·  di*_dg=1 ↔ di*_2∈1~5
    bd1_11∈{1,8} ↔ bd2_31=8  ·  bd1_11=9 → bd2_31=9 (역은 아니다)

`bd1_11=9` 인 81명은 전원 `bd2_31=9` 였지만 **역은 성립하지 않는다** — 주 2~3회
마신다고 답하고(`bd1_11=5`) 7잔 빈도만 모르는 사람이 2명 있다. 전원 대조는 그 둘도
통과하므로 코드는 맞고, 표기만 한쪽 방향이다.

**가족력은 이 대조로 검증되지 않는다.** 앱은 한 칸(있다/없다/모른다)으로 받고
조사는 세 문항이라, 되돌리기에 쓰는 규칙이 검산 대상과 같은 규칙이 되어 순환한다.
그래서 손으로 적은 사례를 따로 확인한다.

python3 checks/check_app_path.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "prep"))
import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402
import app_input as A                                     # noqa: E402
import data as D                                           # noqa: E402
import features as F                                      # noqa: E402
import model as M                                          # noqa: E402

ok = bad = 0


def chk(label, cond, note=""):
    global ok, bad
    if cond: ok += 1
    else:    bad += 1
    print(f"  {'✅' if cond else '❌'} {label} {note}")


# ── 원자료 → 앱 답. 검산 전용이다 ──────────────────────────────────────────
EVER_BACK  = {1.0: "있다", 2.0: "있다", 3.0: "없다", 9.0: "모른다"}
NOW_BACK   = {1.0: "매일", 2.0: "가끔", 3.0: "과거", 8.0: None, 9.0: "모른다"}
DX_BACK    = {0.0: "없다", 1.0: "있다"}
MED_BACK   = {1.0: "복용", 2.0: "복용", 3.0: "복용", 4.0: "복용", 5.0: "안함", 8.0: None}
DRINK_BACK = {1.0: "전혀", 2.0: "월1회미만", 3.0: "월1회", 4.0: "월2-4회",
              5.0: "주2-3회", 6.0: "주4회이상", 8.0: "전혀", 9.0: "모른다"}
BINGE_BACK = {1.0: "전혀없음", 2.0: "월1회미만", 3.0: "월1회",
              4.0: "주1회", 5.0: "거의매일", 8.0: None, 9.0: "모른다"}
FAM_BACK   = {1.0: "있다", 0.0: "없다"}                     # NaN → "모른다"


def as_answers(raw, fam):
    """원자료 한 줄 → 앱 답 한 벌. fam 은 `build()` 가 만든 가족력 값이다."""
    return dict(
        age=float(raw.age), sex="남" if raw.sex == 1 else "여",
        height_cm=float(raw.he_ht), weight_kg=float(raw.he_wt),
        dm_family=FAM_BACK.get(fam, "모른다"),
        smoked_ever=EVER_BACK[float(raw.bs1_1)],
        smoking_now=NOW_BACK[float(raw.bs3_1)],
        htn_dx=DX_BACK[float(raw.di1_dg)], htn_med=MED_BACK[float(raw.di1_2)],
        dyslip_dx=DX_BACK[float(raw.di2_dg)], dyslip_med=MED_BACK[float(raw.di2_2)],
        drink_freq=DRINK_BACK[float(raw.bd1_11)], binge_freq=BINGE_BACK[float(raw.bd2_31)],
    )


ch, _ = D.load_cohort()
X_all = F.build(ch)
keep  = X_all["bmi"].notna().values
X, C  = X_all[keep].reset_index(drop=True), ch[keep].reset_index(drop=True)

print(f"[전원 대조 — {len(X):,}명]")
rows = [A.to_model(as_answers(C.iloc[i], X.dm_family.iloc[i])) for i in range(len(X))]
app  = pd.concat(rows, ignore_index=True)

left  = M.prepare(X, M.ELEVEN).reset_index(drop=True)
right = M.prepare(app, M.ELEVEN).reset_index(drop=True)
for c in M.ELEVEN:
    a, b = left[c].to_numpy(float), right[c].to_numpy(float)
    n = int((~np.isclose(a, b, rtol=0, atol=0, equal_nan=True)).sum())
    chk(f"{c:11s} 전원 일치", n == 0, "" if n == 0 else f"← {n}명 다르다")

pipe, _ = M.load()
pa, pb = M.predict(pipe, X), M.predict(pipe, app)
chk("확률도 전원 일치", np.array_equal(pa, pb),
    f"최대 차이 {np.abs(pa - pb).max():.3g}")

print("\n[가족력 — 손으로 적은 사례. 위 대조로는 검증되지 않는다]")
CASES = [  # (부, 모, 형제자매, 명세가 고르라는 앱 답, 모델 값)
    (0, 0, 0, "없다",   0.0),
    (0, 0, 8, "없다",   0.0),   # 형제자매 8 = 비해당(외동)
    (1, 0, 0, "있다",   1.0),
    (0, 1, 0, "있다",   1.0),
    (0, 0, 1, "있다",   1.0),
    (1, 9, 0, "있다",   1.0),   # 한 명이라도 '예' 면 있다
    (0, 9, 0, "모른다", np.nan),  # 진단받은 사람 없고 한 명이라도 모르면 모른다
    (0, 9, 8, "모른다", np.nan),
    (9, 9, 9, "모른다", np.nan),
]
for f1, f2, f3, want_answer, want_value in CASES:
    raw = pd.DataFrame({"he_dmfh1": [float(f1)], "he_dmfh2": [float(f2)],
                        "he_dmfh3": [float(f3)]})
    train = float(F.diabetes_family_history(raw).iloc[0])
    app_v = float(A.FAMILY[want_answer]) if want_answer != "모른다" else np.nan
    same  = (np.isnan(train) and np.isnan(want_value)) or train == want_value
    chk(f"부{f1}·모{f2}·형제{f3} → '{want_answer}'",
        same and ((np.isnan(app_v) and np.isnan(want_value)) or app_v == want_value),
        f"(학습 {train})")

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

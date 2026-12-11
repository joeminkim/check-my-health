"""앱의 12칸 답 → 모델 입력 11개.

**명세는 `docs/app_questions.md`.** 이 파일은 그 명세의 구현이고, 규칙을 새로 짓지 않는다.

경계는 이렇게 나눈다.
  · **앱의 답을 해석하는 일**(보기 → 원자료 코드, 나이 상한)은 여기에 둔다.
  · **코드를 모델 값으로 바꾸는 일**은 `features.py` 의 함수를 **그대로 부른다** —
    `smoking_status()` · `drink_days_per_week()` · `binge_frequency()` ·
    `body_mass_index()` · `taking_medication()` · `_yes_no()`.

예측은 `model.predict()` 로만 한다. 이 모듈이 돌려주는 표를 거기에 넘긴다.

실행:  python3 prep/app_input.py        자체 검산
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import features as F                                      # noqa: E402
from model import AGE_CAP, ELEVEN                         # noqa: E402

# ── 보기 → 원자료 코드. 명세의 표를 그대로 옮긴다 ──────────────────────────
SEX    = {"남": 1.0, "여": 2.0}
YESNO  = {"있다": 1, "없다": 0}                       # 진단 여부 (DI1_dg · DI2_dg)
MED    = {"복용": 1, "안함": 5}                        # 약 복용 (DI1_2 · DI2_2), 건너뜀 → 8
FAMILY = {"있다": 1.0, "없다": 0.0, "모른다": np.nan}  # 앱은 한 칸, 조사는 세 문항
EVER   = {"있다": 2, "없다": 3, "모른다": 9}           # BS1_1 — 5갑 기준은 묻지 않는다
NOW    = {"매일": 1, "가끔": 2, "과거": 3, "모른다": 9}  # BS3_1, 건너뜀 → 8
DRINK  = {"전혀": 1, "월1회미만": 2, "월1회": 3,
          "월2-4회": 4, "주2-3회": 5, "주4회이상": 6, "모른다": 9}      # BD1_11
BINGE  = {"전혀없음": 1, "월1회미만": 2, "월1회": 3,
          "주1회": 4, "거의매일": 5, "모른다": 9}                        # BD2_31

MIN_AGE = 19                                               # 학습 대상자 정의


class 입력오류(ValueError):
    """사용자에게 되묻는다. 확률을 보여주지 않는다."""


def _pick(table, value, field):
    if value not in table:
        raise 입력오류(f"{field}: '{value}' 는 보기에 없다. 가능한 답 — {list(table)}")
    return table[value]


def _positive(value, field, whole=False):
    """양의 유한한 숫자. 폼에서 넘어오는 숫자 문자열("170")은 받는다.

    **불리언은 거부한다.** 파이썬에서 `bool` 은 `int` 의 자식이라 `float(True)` 가 1.0 이
    되고, 키 True 가 1 cm 로 읽혀 체질량지수 700000 을 만든다. 오류 없이 통과한다.
    """
    if isinstance(value, bool):
        raise 입력오류(f"{field}: 참/거짓이 아니라 숫자여야 한다 ({value!r})")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise 입력오류(f"{field}: 숫자가 아니다 ({value!r})")
    if not math.isfinite(v) or v <= 0:
        raise 입력오류(f"{field}: 양의 유한한 숫자여야 한다 ({value!r})")
    if whole and v != int(v):
        raise 입력오류(f"{field}: 만 나이는 정수여야 한다 ({value!r})")
    return v


def to_model(a: dict) -> pd.DataFrame:
    """12칸 답 한 사람 → 모델 입력 11개 한 줄. 모르는 값은 NaN 으로 남긴다."""
    # ── 나이 ────────────────────────────────────────────────────────────
    age = _positive(a["age"], "나이", whole=True)
    if age < MIN_AGE:
        raise 입력오류(f"나이: 만 {MIN_AGE}세 이상만 쓸 수 있다 ({age:g}세)")
    age_in = min(age, AGE_CAP)        # 원자료가 80에서 잘려 있다 — D-050

    # ── 키·몸무게 ───────────────────────────────────────────────────────
    ht = _positive(a["height_cm"], "키")
    wt = _positive(a["weight_kg"], "몸무게")

    # ── 흡연: 두 질문. '피운 적 없다' 면 두 번째를 건너뛰고 8(비해당) ────
    ever = _pick(EVER, a["smoked_ever"], "흡연 경험")
    now  = 8 if ever == EVER["없다"] else _pick(NOW, a["smoking_now"], "현재 흡연")

    # ── 약: 진단이 '없다' 면 건너뛰고 8(비해당) ─────────────────────────
    def dx_med(dx_key, med_key, label):
        dx = _pick(YESNO, a[dx_key], f"{label} 진단")
        med = 8 if dx == YESNO["없다"] else _pick(MED, a[med_key], f"{label} 약")
        return dx, med

    htn_dx, htn_med = dx_med("htn_dx", "htn_med", "고혈압")
    dys_dx, dys_med = dx_med("dyslip_dx", "dyslip_med", "이상지질혈증")

    # ── 음주: '전혀' 면 7잔 문항을 건너뛰고 8(비해당) → 전처리가 1 로 바꾼다 ──
    drink = _pick(DRINK, a["drink_freq"], "음주 빈도")
    binge = 8 if drink == DRINK["전혀"] else _pick(BINGE, a["binge_freq"], "7잔 이상 빈도")

    # ── 코드 → 모델 값. 변환은 features.py 의 함수가 한다 ───────────────
    smoke_raw = pd.DataFrame({"bs1_1": [float(ever)], "bs3_1": [float(now)]})
    row = {
        "age":        age_in,
        "bmi":        float(F.body_mass_index(ht, wt)),
        "sex":        _pick(SEX, a["sex"], "성별"),
        "htn_dx":     float(F._yes_no(pd.Series([float(htn_dx)])).iloc[0]),
        "htn_med":    float(F.taking_medication(pd.Series([float(htn_med)])).iloc[0]),
        "dyslip_dx":  float(F._yes_no(pd.Series([float(dys_dx)])).iloc[0]),
        "dyslip_med": float(F.taking_medication(pd.Series([float(dys_med)])).iloc[0]),
        "smoking":    float(F.smoking_status(smoke_raw).iloc[0]),
        "dm_family":  _pick(FAMILY, a["dm_family"], "가족력"),
        "binge":      F.binge_frequency(binge),
        "drink_week": float(F.drink_days_per_week(
                          pd.DataFrame({"bd1_11": [float(drink)]})).iloc[0]),
    }
    return pd.DataFrame([row])[ELEVEN]


if __name__ == "__main__":
    import model as M

    pipe, _ = M.load()
    보통 = dict(age=52, sex="남", height_cm=172.0, weight_kg=78.0,
                dm_family="없다", smoked_ever="있다", smoking_now="매일",
                htn_dx="있다", htn_med="복용", dyslip_dx="없다", dyslip_med=None,
                drink_freq="주2-3회", binge_freq="월1회")
    ok = bad = 0

    def chk(label, cond, note=""):
        global ok, bad
        if cond: ok += 1
        else:    bad += 1
        print(f"  {'✅' if cond else '❌'} {label} {note}")

    x = to_model(보통)
    chk("11칸이 나온다", list(x.columns) == ELEVEN and len(x) == 1)
    chk("확률이 나온다", 0 < float(M.predict(pipe, x)[0]) < 1, f"{float(M.predict(pipe, x)[0]):.4f}")

    print("\n[나이 상한]")
    for age, want in [(79, 79.0), (80, 80.0), (83, 80.0), (120, 80.0)]:
        got = float(to_model({**보통, "age": age}).age.iloc[0])
        chk(f"{age}세 → {want:g}", got == want, f"(실제 {got:g})")
    for age in (18, 0, -5):
        try:
            to_model({**보통, "age": age}); chk(f"{age}세는 막는다", False)
        except 입력오류:
            chk(f"{age}세는 막는다", True)

    print("\n[키·몸무게 — 막아야 하는 것]")
    for ht, wt, why in [(0, 70, "키 0"), (-170, 70, "키 음수"), (170, 0, "몸무게 0"),
                        (float("inf"), 70, "키 무한대"), (float("nan"), 70, "키 NaN"),
                        ("abc", 70, "글자"), (None, 70, "빈값"),
                        (True, 70, "키 True"), (170, True, "몸무게 True")]:
        try:
            to_model({**보통, "height_cm": ht, "weight_kg": wt})
            chk(f"{why} 를 막는다", False, "← 통과했다")
        except 입력오류:
            chk(f"{why} 를 막는다", True)

    print("\n[키·몸무게 — 받아야 하는 것]")
    want = float(to_model({**보통, "height_cm": 170.0, "weight_kg": 70.0}).bmi.iloc[0])
    got  = float(to_model({**보통, "height_cm": "170", "weight_kg": "70"}).bmi.iloc[0])
    chk("문자열 '170' 은 170 과 같은 결과", got == want, f"{got:.4f}")

    print("\n[나이는 정수만]")
    for age, keep in [(52, True), (52.0, True), (52.5, False), (80.5, False)]:
        try:
            to_model({**보통, "age": age}); chk(f"{age} → {'받는다' if keep else '막는다'}", keep)
        except 입력오류:
            chk(f"{age} → {'받는다' if keep else '막는다'}", not keep)
    try:
        to_model({**보통, "age": True}); chk("나이 True 를 막는다", False)
    except 입력오류:
        chk("나이 True 를 막는다", True)

    print("\n[건너뛰기]")
    x = to_model({**보통, "drink_freq": "전혀", "binge_freq": None})
    chk("음주 '전혀' → 7잔 묻지 않고 1", float(x.binge.iloc[0]) == 1.0
        and float(x.drink_week.iloc[0]) == 0.0)
    x = to_model({**보통, "smoked_ever": "없다", "smoking_now": None})
    chk("'피운 적 없다' → 현재 묻지 않고 비흡연 0", float(x.smoking.iloc[0]) == 0.0)
    x = to_model({**보통, "htn_dx": "없다", "htn_med": None})
    chk("고혈압 '없다' → 약 묻지 않고 0", float(x.htn_med.iloc[0]) == 0.0)

    print("\n[모름]")
    x = to_model({**보통, "dm_family": "모른다", "smoked_ever": "모른다",
                  "smoking_now": "모른다", "drink_freq": "모른다", "binge_freq": "모른다"})
    chk("네 칸이 NaN 으로 남는다",
        all(np.isnan(float(x[c].iloc[0])) for c in ("dm_family", "smoking", "drink_week", "binge")))
    chk("prepare() 가 -1 로 바꾼다",
        all(float(M.prepare(x, ELEVEN)[c].iloc[0]) == -1.0
            for c in ("dm_family", "smoking", "drink_week", "binge")))
    chk("그래도 확률이 나온다", 0 < float(M.predict(pipe, x)[0]) < 1,
        f"{float(M.predict(pipe, x)[0]):.4f}")
    x = to_model({**보통, "drink_freq": "모른다", "binge_freq": "주1회"})
    chk("음주 모름 + 7잔 응답도 받는다 (학습 표본에는 0명)",
        np.isnan(float(x.drink_week.iloc[0])) and float(x.binge.iloc[0]) == 4.0)

    print("\n[보기 밖의 답]")
    for field, val in [("sex", "남자"), ("drink_freq", "매일"), ("dm_family", "아마도")]:
        try:
            to_model({**보통, field: val}); chk(f"{field}='{val}' 을 막는다", False)
        except 입력오류:
            chk(f"{field}='{val}' 을 막는다", True)

    print(f"\n{ok}/{ok + bad} 통과")
    sys.exit(1 if bad else 0)

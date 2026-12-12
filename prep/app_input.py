"""앱의 답 → 모델 입력 11개, 그리고 적용 대상인지 판정.

앱이 묻는 칸은 **모델에 들어가는 12칸 + 모델에 안 들어가는 2칸**이다. 뒤의 둘은
확률을 계산하려고 묻는 게 아니라, **이 사람에게 모델을 써도 되는지** 가리려고 묻는다
(당뇨 진단 이력 · 임신 — 임신은 여성에게만). 그래서 남성은 13칸, 여성은 14칸이다.

**명세는 `docs/app_questions.md`.** 이 파일은 그 명세의 구현이고, 규칙을 새로 짓지 않는다.
**적용 대상 조건의 출처는 `prep/data.py` 의 `cohort_mask()`.** 여기서 새로 정하지 않는다.

경계는 이렇게 나눈다.
  · **앱의 답을 해석하는 일**(보기 → 원자료 코드, 나이 상한)은 여기에 둔다.
  · **코드를 모델 값으로 바꾸는 일**은 `features.py` 의 함수를 **그대로 부른다** —
    `smoking_status()` · `drink_frequency()` · `binge_frequency()` ·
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
from model import AGE_CAP, BMI_RANGE, ELEVEN              # noqa: E402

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

# ── 적용 대상 판정용. 모델 입력이 아니다 ──────────────────────────────────
DM_DX = {"없다": 0, "있다": 1, "모른다": 9}   # DE1_dg·DE1_31·DE1_32 를 한 칸으로 묻는다
PREG  = {"아니오": 0, "예": 1, "모른다": 9}    # HE_DPRG — 여성에게만 묻는다

MIN_AGE = 19                                               # 학습 대상자 정의

# 키·몸무게의 물리적 한계. 이 밖은 **오타**다 — 학습 범위와 다른 이야기다.
# (학습 표본은 키 130.7~193.0cm · 몸무게 30.6~141.8kg 이었다.)
HT_RANGE = (50.0, 250.0)
WT_RANGE = (10.0, 400.0)


class 거부(ValueError):
    """확률을 보여주지 않는다. 아래 둘 중 하나다."""


class 입력오류(거부):
    """답이 보기에 없거나 숫자가 아니다. **사용자에게 되묻는다.**"""


class 적용대상아님(거부):
    """답은 멀쩡하다. 이 사람에게 모델을 쓸 수 없다는 뜻이다.

    앱은 입력오류와 **다르게** 다뤄야 한다. 되묻는 것은 틀린 응답이다 —
    다시 입력해도 결과가 같고, 사용자는 자기가 뭘 잘못 적었는지 찾게 된다.
    왜 쓸 수 없는지 설명하는 화면을 보여야 한다.

    둘을 형제로 둔 이유. `적용대상아님` 을 `입력오류` 의 하위로 두면 기존
    `except 입력오류` 가 그대로 돌아 편하지만, 앱이 두 경우에 같은 화면을
    보여주는 실수를 코드가 막지 못한다. 공통 조상 `거부` 를 두고 갈라 놓으면
    **둘 중 하나를 고르지 않고는 잡을 수 없다.**
    """


def _pick(table, value, field):
    """보기 표에서 고른다. 칸이 아예 없으면 value 가 None 이 되어 여기서 걸린다 —
    `a["x"]` 로 읽으면 KeyError 가 그대로 새어 나가 스택 트레이스가 사용자에게 간다.
    HTTP 로 들어오는 폼은 칸을 빼먹을 수 있으므로 `a.get()` 으로 읽는다."""
    try:
        inside = value in table
    except TypeError:
        # 배열·딕셔너리는 해시가 안 되어 `in` 이 TypeError 를 낸다. 그대로 두면
        # 500 이 나간다 — JSON 으로 아무 형태나 들어올 수 있으므로 여기서 받는다.
        raise 입력오류(f"{field}: 값이 글자나 숫자가 아니다 ({type(value).__name__})")
    if not inside:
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
    except OverflowError:
        # JSON 정수는 자리수 제한이 없다. 10**400 같은 값은 float() 가
        # OverflowError 를 내는데, ValueError 가 아니므로 전에는 500 이 나갔다.
        raise 입력오류(f"{field}: 숫자가 너무 크다")
    except (TypeError, ValueError):
        raise 입력오류(f"{field}: 숫자가 아니다 ({value!r})")
    if not math.isfinite(v) or v <= 0:
        raise 입력오류(f"{field}: 양의 유한한 숫자여야 한다 ({value!r})")
    if whole and v != int(v):
        raise 입력오류(f"{field}: 만 나이는 정수여야 한다 ({value!r})")
    return v


def check_eligible(a: dict) -> None:
    """학습 대상자 정의 밖의 사람을 막는다. 통과하면 아무것도 돌려주지 않는다.

    `prep/data.py` 의 `cohort_mask()` 는 일곱 조건으로 대상을 가린다. 그중
    **셋만 여기서 막는다.**

        막는다 — 사람에 관한 조건
            age >= 19                            19세 이상
            he_dprg.isna()                       임신 중이 아님
            de1_* 로 진단받지 않음 · 알 수 있음    당뇨 진단 이력

        막지 않는다 — 자료를 얻을 수 있었나에 관한 조건
            he_fst.notna()                       채혈을 받았음
            he_fst >= 8                          공복 8시간을 지켰음
            he_hba1c.notna()                     당화혈색소가 측정됨

    뒤의 셋을 막지 않는 이유 — **앱 사용자는 정의상 그 검사를 받지 않은 사람**이다.
    받았다면 이 앱이 필요 없다. 다만 학습 표본이 '공복으로 와서 피를 뽑은 사람' 으로
    한정돼 있다는 치우침은 남는다. 막을 수 없는 종류이므로 기록해 두고 2024년
    평가에서 다시 본다 — D-055.

    나이 상한 80은 막는 조건이 아니다. 원자료가 80에서 잘려 있어 83세를 80으로
    넣는 것이고, 그 사람을 내보내지는 않는다 — D-050.

    **체질량지수 범위는 여기서 보지 않는다.** 그것도 `적용대상아님` 이지만
    `cohort_mask()` 의 조건이 아니라 **학습 자료가 실제로 본 범위**의 문제이고,
    보려면 키·몸무게가 필요하다. 이 함수를 네 칸(나이·성별·당뇨 진단·임신)으로
    끝내면 **대상에서 빠진 사람을 검사할 때** 그 네 칸만 만들어 넣을 수 있다
    (`checks/check_eligibility.py`). 그래서 체질량지수는 `to_model()` 이
    계산한 직후에 본다 — D-057.
    """
    age = _positive(a.get("age"), "나이", whole=True)
    if age < MIN_AGE:
        raise 적용대상아님(
            f"만 {MIN_AGE}세 이상만 쓸 수 있습니다 (적으신 나이: {age:g}세). "
            "10~18세는 혈액검사 수치는 있어도 당뇨 진단 여부를 확인할 수 없어 "
            "학습에서 제외했습니다.")

    dm = _pick(DM_DX, a.get("dm_dx"), "당뇨 진단")
    if dm == DM_DX["있다"]:
        raise 적용대상아님(
            "이미 당뇨병 진단을 받으신 분께는 쓸 수 없습니다. 이 앱은 "
            "'검사를 받아볼 만한지' 를 알려주는 것이고, 진단받은 분은 학습에서 "
            "제외했습니다. 치료 중이시라면 담당 의료진의 안내를 따르세요.")
    if dm == DM_DX["모른다"]:
        raise 적용대상아님(
            "당뇨병 진단을 받으셨는지 확인되지 않으면 쓸 수 없습니다. 학습에서도 "
            "진단 여부가 불명인 사람을 제외했습니다.")

    if _pick(SEX, a.get("sex"), "성별") == SEX["여"]:        # 남성에게는 묻지 않는다
        if _pick(PREG, a.get("pregnant"), "임신") != PREG["아니오"]:
            raise 적용대상아님(
                "임신 중이시거나 임신 여부가 확인되지 않으면 쓸 수 없습니다. "
                "임신 중에는 혈당 판정 기준이 다르고, 학습에서도 제외했습니다.")



def _range(value, field, lo_hi, unit):
    """양의 유한한 숫자이고, 물리적으로 가능한 범위 안인지 본다.

    범위를 보지 않으면 키 1cm 가 통과하고 **체질량지수 780,000** 이 되는데,
    모델은 멈추지 않고 **확률 1.0 을 돌려준다.** 범주형은
    `handle_unknown="error"` 가 지켜 주지만 **연속형에는 그런 장치가 없다** —
    표준화하고 계수를 곱하면 시그모이드가 그냥 포화한다. 오류가 아니라
    "100% 입니다" 로 나가는 것이 더 나쁘다 — D-057.
    """
    v = _positive(value, field)
    lo, hi = lo_hi
    if not (lo <= v <= hi):
        raise 입력오류(f"{field}: {lo:g}~{hi:g}{unit} 사이여야 한다 ({v:g}{unit})")
    return v


def to_model(a: dict) -> pd.DataFrame:
    """앱의 답 한 사람 → 모델 입력 11개 한 줄. 모르는 값은 NaN 으로 남긴다.

    **먼저 적용 대상인지 가린다.** 대상이 아니면 `적용대상아님` 으로 멈추고
    입력을 만들지 않는다 — 쓸 수 없는 사람의 확률을 실수로 계산하지 못하게.
    """
    check_eligible(a)
    age = _positive(a.get("age"), "나이", whole=True)
    age_in = min(age, AGE_CAP)        # 원자료가 80에서 잘려 있다 — D-050

    # ── 키·몸무게 ───────────────────────────────────────────────────────
    # 두 단계로 막는다. **성격이 다르다** — 키 1cm 는 오타이고(400),
    # 체질량지수 88 은 실재하지만 학습이 본 적 없는 값이다(422). 범주형은
    # handle_unknown="error" 가 지키지만 연속형에는 그런 장치가 없어서,
    # 가드가 없으면 시그모이드가 포화해 **"확률 1.0" 이 200 으로 나간다** — D-057.
    ht = _range(a.get("height_cm"), "키", HT_RANGE, "cm")
    wt = _range(a.get("weight_kg"), "몸무게", WT_RANGE, "kg")
    bmi = float(F.body_mass_index(ht, wt))
    lo, hi = BMI_RANGE
    if not (lo <= bmi <= hi):
        # 숫자를 두 자리로 적는다. 48.03 을 "48.0" 으로 보여주면 경계가 48.0 인데
        # 왜 막혔는지 알 수 없다.
        #
        # **이 경계는 우리가 정한 것이다.** 학습 표본 9,124명의 관측 범위가
        # 12.4619~47.9567 이었고 그것을 바깥으로 둥글린 값이 12.4~48.0 이다.
        # 처음에 "모델이 학습한 범위" 라고 적었는데 틀렸다 — 모델은 범위를 배우지
        # 않는다. 임상 기준도 아니다. 검사 필요성은 진료지침을 가리킨다 (D-057).
        raise 적용대상아님(
            f"이 입력은 이 앱이 결과를 내는 범위를 벗어나 확률을 표시할 수 없습니다. "
            f"계산된 체질량지수는 {bmi:.2f} 이고, 이 앱이 결과를 내는 범위는 "
            f"{lo:.1f}~{hi:.1f} 입니다. 이 범위는 학습 표본의 관측 범위를 바깥으로 "
            f"둥글린 값이어서, 그 밖에서는 모델이 본 적 없는 값을 밀어 넣는 셈이 "
            f"되어 확률을 믿을 수 없습니다. "
            f"{lo:.1f}~{hi:.1f} 은 **우리가 정한 표시 범위이고 임상 기준이 아닙니다.** "
            + ("검사가 필요한지는 임상 기준을 따릅니다 — 2025 대한당뇨병학회 "
               "진료지침은 위험인자가 있는 19세 이상 성인, 또는 35세 이상 모든 "
               "성인에게 혈당 검사를 권고합니다. 의료진과 상의하세요."
               if bmi > hi else "키와 몸무게를 다시 확인해 주세요."))

    # ── 흡연: 두 질문. '피운 적 없다' 면 두 번째를 건너뛰고 8(비해당) ────
    ever = _pick(EVER, a.get("smoked_ever"), "흡연 경험")
    now  = 8 if ever == EVER["없다"] else _pick(NOW, a.get("smoking_now"), "현재 흡연")

    # ── 약: 진단이 '없다' 면 건너뛰고 8(비해당) ─────────────────────────
    def dx_med(dx_key, med_key, label):
        dx = _pick(YESNO, a.get(dx_key), f"{label} 진단")
        med = 8 if dx == YESNO["없다"] else _pick(MED, a.get(med_key), f"{label} 약")
        return dx, med

    htn_dx, htn_med = dx_med("htn_dx", "htn_med", "고혈압")
    dys_dx, dys_med = dx_med("dyslip_dx", "dyslip_med", "이상지질혈증")

    # ── 음주: '전혀' 면 7잔 문항을 건너뛰고 8(비해당) → 전처리가 1 로 바꾼다 ──
    drink = _pick(DRINK, a.get("drink_freq"), "음주 빈도")
    binge = 8 if drink == DRINK["전혀"] else _pick(BINGE, a.get("binge_freq"), "7잔 이상 빈도")

    # ── 코드 → 모델 값. 변환은 features.py 의 함수가 한다 ───────────────
    smoke_raw = pd.DataFrame({"bs1_1": [float(ever)], "bs3_1": [float(now)]})
    row = {
        "age":        age_in,
        "bmi":        bmi,
        "sex":        _pick(SEX, a.get("sex"), "성별"),
        "htn_dx":     float(F._yes_no(pd.Series([float(htn_dx)])).iloc[0]),
        "htn_med":    float(F.taking_medication(pd.Series([float(htn_med)])).iloc[0]),
        "dyslip_dx":  float(F._yes_no(pd.Series([float(dys_dx)])).iloc[0]),
        "dyslip_med": float(F.taking_medication(pd.Series([float(dys_med)])).iloc[0]),
        "smoking":    float(F.smoking_status(smoke_raw).iloc[0]),
        "dm_family":  _pick(FAMILY, a.get("dm_family"), "가족력"),
        "binge":      F.binge_frequency(binge),
        "drink_week": float(F.drink_frequency(
                          pd.DataFrame({"bd1_11": [float(drink)]})).iloc[0]),
    }
    return pd.DataFrame([row])[ELEVEN]


if __name__ == "__main__":
    import model as M

    pipe, _ = M.load()
    보통 = dict(age=52, sex="남", height_cm=172.0, weight_kg=78.0,
                dm_dx="없다",                       # 적용 대상 판정용 — 모델 입력 아님
                dm_family="없다", smoked_ever="있다", smoking_now="매일",
                htn_dx="있다", htn_med="복용", dyslip_dx="없다", dyslip_med=None,
                drink_freq="주2-3회", binge_freq="월1회")
    여자 = {**보통, "sex": "여", "pregnant": "아니오"}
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
    for age, kind in [(18, 적용대상아님), (0, 입력오류), (-5, 입력오류)]:
        try:
            to_model({**보통, "age": age}); chk(f"{age}세는 막는다", False)
        except 거부 as e:
            chk(f"{age}세는 막는다", isinstance(e, kind), f"({type(e).__name__})")

    print("\n[적용 대상 게이트 — cohort_mask() 의 사람 조건 셋]")
    막아야 = [
        ("당뇨 진단 있음",   {**보통, "dm_dx": "있다"}),
        ("당뇨 진단 불명",   {**보통, "dm_dx": "모른다"}),
        ("임신 중",         {**여자, "pregnant": "예"}),
        ("임신 여부 불명",   {**여자, "pregnant": "모른다"}),
        ("19세 미만",       {**보통, "age": 18}),
    ]
    for why, a in 막아야:
        try:
            to_model(a); chk(f"{why} 를 막는다", False)
        except 적용대상아님:
            chk(f"{why} 를 막는다", True)
        except 입력오류:
            chk(f"{why} 를 막는다", False, "(입력오류로 잡혔다 — 되묻는 화면이 나온다)")

    받아야 = [("여성·임신 아님", 여자),
              ("남성 — 임신을 묻지 않는다", {k: v for k, v in 보통.items()})]
    for why, a in 받아야:
        try:
            x = to_model(a)
            chk(f"{why} 은 통과", list(x.columns) == ELEVEN)
        except 거부 as e:
            chk(f"{why} 은 통과", False, f"({type(e).__name__}: {e})")

    chk("남성에게 pregnant 가 없어도 된다", "pregnant" not in 보통)
    for field, val in [("dm_dx", "있을수도"), ("pregnant", "글쎄")]:
        a = {**여자, field: val}
        try:
            to_model(a); chk(f"{field}='{val}' 은 입력오류", False)
        except 적용대상아님:
            chk(f"{field}='{val}' 은 입력오류", False, "(적용대상아님으로 잡혔다)")
        except 입력오류:
            chk(f"{field}='{val}' 은 입력오류", True)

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
        and float(x.drink_week.iloc[0]) == 1.0)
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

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

앱의 예측은 `model.onnx_predict()` 로 한다. 이 모듈이 돌려주는 표를 거기에 넘긴다.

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


class RejectionError(ValueError):
    """확률을 보여주지 않는다. 아래 둘 중 하나다."""


class InputError(RejectionError):
    """답이 보기에 없거나 숫자가 아니다. **사용자에게 되묻는다.**"""


class NotEligibleError(RejectionError):
    """답은 멀쩡하다. 이 사람에게 모델을 쓸 수 없다는 뜻이다.

    앱은 입력오류와 **다르게** 다뤄야 한다. 되묻는 것은 틀린 응답이다 —
    다시 입력해도 결과가 같고, 사용자는 자기가 뭘 잘못 적었는지 찾게 된다.
    왜 쓸 수 없는지 설명하는 화면을 보여야 한다.

    둘을 형제로 둔 이유. `NotEligibleError` 를 `InputError` 의 하위로 두면 기존
    `except InputError` 가 그대로 돌아 편하지만, 앱이 두 경우에 같은 화면을
    보여주는 실수를 코드가 막지 못한다. 공통 조상 `RejectionError` 를 두고 갈라 놓으면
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
        raise InputError(f"{field}: 값이 글자나 숫자가 아니다 ({type(value).__name__})")
    if not inside:
        raise InputError(f"{field}: '{value}' 는 보기에 없다. 가능한 답 — {list(table)}")
    return table[value]


def _positive(value, field, whole=False):
    """양의 유한한 숫자. 폼에서 넘어오는 숫자 문자열("170")은 받는다.

    **불리언은 거부한다.** 파이썬에서 `bool` 은 `int` 의 자식이라 `float(True)` 가 1.0 이
    되고, 키 True 가 1 cm 로 읽혀 체질량지수 700000 을 만든다. 오류 없이 통과한다.
    """
    if isinstance(value, bool):
        raise InputError(f"{field}: 참/거짓이 아니라 숫자여야 한다 ({value!r})")
    try:
        v = float(value)
    except OverflowError:
        # JSON 정수는 자리수 제한이 없다. 10**400 같은 값은 float() 가
        # OverflowError 를 내는데, ValueError 가 아니므로 전에는 500 이 나갔다.
        raise InputError(f"{field}: 숫자가 너무 크다")
    except (TypeError, ValueError):
        raise InputError(f"{field}: 숫자가 아니다 ({value!r})")
    if not math.isfinite(v) or v <= 0:
        raise InputError(f"{field}: 양의 유한한 숫자여야 한다 ({value!r})")
    if whole and v != int(v):
        raise InputError(f"{field}: 만 나이는 정수여야 한다 ({value!r})")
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

    **체질량지수 범위는 여기서 보지 않는다.** 그것도 `NotEligibleError` 지만
    `cohort_mask()` 의 조건이 아니라 **학습 자료가 실제로 본 범위**의 문제이고,
    보려면 키·몸무게가 필요하다. 이 함수를 네 칸(나이·성별·당뇨 진단·임신)으로
    끝내면 **대상에서 빠진 사람을 검사할 때** 그 네 칸만 만들어 넣을 수 있다
    (`checks/check_eligibility.py`). 그래서 체질량지수는 `to_model()` 이
    계산한 직후에 본다 — D-057.
    """
    age = _positive(a.get("age"), "나이", whole=True)
    if age < MIN_AGE:
        raise NotEligibleError(
            f"만 {MIN_AGE}세 이상만 쓸 수 있습니다 (적으신 나이: {age:g}세). "
            "10~18세는 혈액검사 수치는 있어도 당뇨 진단 여부를 확인할 수 없어 "
            "학습에서 제외했습니다.")

    dm = _pick(DM_DX, a.get("dm_dx"), "당뇨 진단")
    if dm == DM_DX["있다"]:
        raise NotEligibleError(
            "이미 당뇨병 진단을 받으신 분께는 쓸 수 없습니다. 이 앱은 "
            "'검사를 받아볼 만한지' 를 알려주는 것이고, 진단받은 분은 학습에서 "
            "제외했습니다. 치료 중이시라면 담당 의료진의 안내를 따르세요.")
    if dm == DM_DX["모른다"]:
        raise NotEligibleError(
            "당뇨병 진단을 받으셨는지 확인되지 않으면 쓸 수 없습니다. 학습에서도 "
            "진단 여부가 불명인 사람을 제외했습니다.")

    if _pick(SEX, a.get("sex"), "성별") == SEX["여"]:        # 남성에게는 묻지 않는다
        if _pick(PREG, a.get("pregnant"), "임신") != PREG["아니오"]:
            raise NotEligibleError(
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
        raise InputError(f"{field}: {lo:g}~{hi:g}{unit} 사이여야 한다 ({v:g}{unit})")
    return v


def to_model(a: dict) -> pd.DataFrame:
    """앱의 답 한 사람 → 모델 입력 11개 한 줄. 모르는 값은 NaN 으로 남긴다.

    **먼저 적용 대상인지 가린다.** 대상이 아니면 `NotEligibleError` 로 멈추고
    입력을 만들지 않는다 — 쓸 수 없는 사람의 확률을 실수로 계산하지 못하게.

    옛 경로다. **동작을 바꾸지 않는다.** 카드 셋을 다루는 새 경로는 아래
    `evaluate_cards()` 고, 변환은 둘이 `_checked_bmi()`·`_input_row()` 를 함께 쓴다 —
    베껴 두면 한쪽만 고쳐져 두 경로가 갈라진다.
    """
    check_eligible(a)
    return _input_row(a, _checked_bmi(a))


def _checked_bmi(a: dict, advice: str | None = None) -> float:
    """키·몸무게를 검사하고 체질량지수를 낸다. 표시 범위 밖이면 `NotEligibleError`.

    `advice` 는 범위를 **넘었을 때** 덧붙일 안내다. 기본값은 당뇨 경로가 쓰던
    문장 그대로이고, 카드가 여럿인 경로는 당뇨 지침을 가리키면 안 되므로
    자기 문장을 넣는다.
    """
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
        raise NotEligibleError(
            f"이 입력은 이 앱이 결과를 내는 범위를 벗어나 확률을 표시할 수 없습니다. "
            f"계산된 체질량지수는 {bmi:.2f} 이고, 이 앱이 결과를 내는 범위는 "
            f"{lo:.1f}~{hi:.1f} 입니다. 이 범위는 학습 표본의 관측 범위를 바깥으로 "
            f"둥글린 값이어서, 그 밖에서는 모델이 본 적 없는 값을 밀어 넣는 셈이 "
            f"되어 확률을 믿을 수 없습니다. "
            f"{lo:.1f}~{hi:.1f} 은 **우리가 정한 표시 범위이고 임상 기준이 아닙니다.** "
            + ((advice or
                "검사가 필요한지는 임상 기준을 따릅니다 — 2025 대한당뇨병학회 "
                "진료지침은 위험인자가 있는 19세 이상 성인, 또는 35세 이상 모든 "
                "성인에게 혈당 검사를 권고합니다. 의료진과 상의하세요.")
               if bmi > hi else "키와 몸무게를 다시 확인해 주세요."))
    return bmi


def _input_row(a: dict, bmi: float) -> pd.DataFrame:
    """답 → 모델 입력 11칸 한 줄. **게이트를 보지 않는다.**

    카드마다 쓰는 칸이 다르지만(지질은 9칸) 셋 다 이 11칸의 부분집합이므로
    **한 번 만들어 카드별로 잘라 쓴다.** 지질이 빼는 `dyslip_dx`·`dyslip_med` 가
    바로 지질의 차단 사유이면서 당뇨·요산의 필수 입력이라, 게이트를 여기서 보면
    한 카드의 사유가 다른 카드를 같이 죽인다 — 계약 3절.
    """
    age = _positive(a.get("age"), "나이", whole=True)
    age_in = min(age, AGE_CAP)        # 원자료가 80에서 잘려 있다 — D-050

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


# ══ v2 · 카드 셋 ═══════════════════════════════════════════════════════════
# 계약은 `docs/api_contract_cards.md`. 여기서 규칙을 새로 짓지 않는다.
# 옛 경로(`to_model`)는 손대지 않았다 — v2 는 별도 주소를 쓴다 (계약 4절).

LIPID_INPUTS = [c for c in ELEVEN if c not in ("dyslip_dx", "dyslip_med")]

# 70세 이상 여성에게는 요산 확률을 보여주지 않는다 — 계약 12절 ㉥.
# 낮게 보는 칸은 **70+ 하나뿐**이다 (실제/예측 2.05). 50-69 는 0.88·0.90 으로 거의
# 맞고 19-49 는 오히려 높게 본다. 같은 사람을 나이만 바꾸면 모델은 1.51% → 1.52% 로
# 거의 안 움직이는데 실제는 1.20% → 3.55% 로 뛴다 — 현실의 턱을 모델이 못 넘는다.
# **턱의 위치는 모른다.** 열 살 단위로 쟀으니 68 일 수도 72 일 수도 있다.
# 몸의 경계도 검사 권고 기준도 아니다. 재학습 때 다시 재면 달라질 수 있다.
URIC_HIDE_AGE = 70

BMI_ADVICE = ("검사가 필요한지는 임상 기준을 따릅니다. 의료진과 상의하세요.")


def _gate_dm(v: dict) -> str | None:
    """당뇨 카드의 적용 대상 판정. 진단·치료 이력을 한 칸으로 묻는다 — 12절 ㉢."""
    if v["dm"] == DM_DX["있다"]:
        return ("이미 당뇨병 진단을 받으신 분께는 혈당 결과를 보여드릴 수 없어요. "
                "학습에서도 진단받은 분을 제외했어요.")
    if v["dm"] == DM_DX["모른다"]:
        return ("당뇨병 진단을 받으셨는지 확인되지 않으면 혈당 결과를 "
                "보여드릴 수 없어요.")
    return None


def _gate_lipid(v: dict) -> str | None:
    """이상지질 카드. 진단과 약이 **정답에 들어가므로** 둘 다 막는다 (누수)."""
    if v["dys_dx"] == YESNO["있다"]:
        return ("콜레스테롤 관련 진단을 받으신 분께는 혈중 지질 결과를 "
                "보여드릴 수 없어요. 학습에서도 제외했어요.")
    if v["dys_med"] == MED["복용"]:
        return ("콜레스테롤을 낮추는 약을 드시는 분께는 혈중 지질 결과를 "
                "보여드릴 수 없어요. 약이 수치를 바꾸기 때문이에요.")
    return None


def _hide_uric(v: dict) -> str | None:
    """요산 확률을 계산은 하되 **보여주지 않을** 사유 코드. 없으면 None.

    70세 이상 여성에서 모델이 절반으로 과소예측하는 것이 세 가지 평가에서
    같은 방향으로 확인됐다 — `docs/calibration_age_sex.md`.

    **코드만 보낸다. 글자는 화면이 가진다** (계약 4절). 전에는 여기서 문장을
    돌려줬는데, 그러면 같은 말이 서버·화면·대본 세 군데에 생긴다.
    """
    if v["sex"] == SEX["여"] and v["age"] >= URIC_HIDE_AGE:
        return "uric_low_70f"
    return None


def _notice_lipid(v: dict) -> str | None:
    """당뇨 **진단**을 받은 사람의 지질 카드에 붙는 안내 — 계약 4절.

    **코드만 보낸다. 글자는 화면이 가진다.** 서버에도 글자가 생기면 대본·화면·
    서버 세 군데가 되고, 어긋나면 사용자가 다른 말을 듣는다.
    """
    if v["dm"] == DM_DX["있다"]:
        return "dm_annual_lipid"
    return None


CARDS = (
    {"id": "dm",    "라벨": "혈당",      "게이트": _gate_dm,
     "입력": ELEVEN,     "onnx": "dm_risk_v1",    "숨김": None,       "안내": None},
    {"id": "lipid", "라벨": "혈중 지질", "게이트": _gate_lipid,
     "입력": LIPID_INPUTS, "onnx": "lipid_risk_v1", "숨김": None,       "안내": _notice_lipid},
    {"id": "uric",  "라벨": "요산",      "게이트": None,
     "입력": ELEVEN,     "onnx": "uric_risk_v1",  "숨김": _hide_uric, "안내": None},
)
# 순서는 후보 순위다 — 계약 12절 ㉡. **확률 크기로 정렬하지 않는다.**
# 비타민D(3위)가 오면 지질과 요산 **사이**에 들어간다. 맨 뒤가 아니다.


def _read_answers(a: dict) -> dict:
    """게이트가 보는 답을 한 번만 읽어 둔다. 보기 밖이면 `InputError`(전역 400)."""
    return {
        "age":     _positive(a.get("age"), "나이", whole=True),
        "sex":     _pick(SEX, a.get("sex"), "성별"),
        "dm":      _pick(DM_DX, a.get("dm_dx"), "당뇨 진단"),
        "dys_dx":  _pick(YESNO, a.get("dyslip_dx"), "이상지질혈증 진단"),
        # 진단이 '없다' 면 약을 묻지 않는다. 자료에서 **약만 쓰고 진단 없는 사람은
        # 0명**이므로(12절 ㉣) 건너뛰어도 걸러지지 않는 사람이 없다.
        "dys_med": (MED["안함"] if _pick(YESNO, a.get("dyslip_dx"), "이상지질혈증 진단")
                    == YESNO["없다"]
                    else _pick(MED, a.get("dyslip_med"), "이상지질혈증 약")),
    }


def _check_common(v: dict, a: dict) -> str | None:
    """셋 모두를 막는 조건. 체질량지수는 변환 때 본다 (키·몸무게가 필요하므로)."""
    if v["age"] < MIN_AGE:
        return (f"만 {MIN_AGE}세 이상만 쓸 수 있어요 (적으신 나이: {v['age']:g}세). "
                "10~18세는 어른과 기준이 달라 학습에서 제외했어요.")
    if v["sex"] == SEX["여"]:                       # 남성에게는 묻지 않는다
        if _pick(PREG, a.get("pregnant"), "임신") != PREG["아니오"]:
            return ("임신 중이시거나 임신 여부가 확인되지 않으면 쓸 수 없어요. "
                    "임신 중에는 기준 자체가 다르고, 학습에서도 제외했어요.")
    return None


def evaluate_cards(a: dict) -> dict:
    """답 한 사람 → 카드별 상태와 모델 입력. **확률은 계산하지 않는다.**

    ONNX 를 읽고 예측하는 것은 API 의 일이다 — 이 모듈은 선언과 판정만 한다.

    계약 3절의 네 단계를 그대로 따른다.

        1  공통 검증          19세 · 임신 · 체질량지수
        2  카드별 적용 대상    질환별 게이트 (요산은 없다)
        3  남은 카드의 필수 답  그 카드가 실제로 쓰는 답만
        4  통과한 카드만 변환

    **3단계는 지금 화면에서 발동하지 않는다.** 진단·약 문항에 '모른다' 보기가
    없어서(`YESNO`·`MED` 에 키가 없다) 답이 비는 경우가 생기지 않는다. 그래도
    단계를 가른다 — 질환이 늘면 **한 카드가 쓰지 않는 입력을 다른 카드가
    필수로 쓰는** 구조가 반드시 다시 생긴다 (계약 3절).

    돌려주는 것:

        {"상태": "ok" | "ineligible",
         "사유": 공통으로 막혔을 때의 설명 | None,
         "카드": [{"id", "라벨", "상태", "사유", "입력", "숨김"}, ...]}

    통과한 카드에는 `"안내"` 가 더 붙는다(없으면 None). 막힌 카드에는 **열쇠가
    아예 없다** — API 는 `.get("안내")` 로 읽는다.

    카드 상태는 `ok` · `ineligible` · `uncomputable` 셋이다. `unavailable`
    (모델 파일을 못 읽음)은 API 가 붙인다.

    `InputError` 는 올려 보낸다 — 카드별로 가르지 않고 요청 전체를 거절한다.
    """
    v = _read_answers(a)

    block_reason = _check_common(v, a)
    if block_reason:
        return {"상태": "ineligible", "사유": block_reason,
                "카드": [{"id": c["id"], "라벨": c["라벨"], "상태": "ineligible",
                         "사유": block_reason, "입력": None, "숨김": None} for c in CARDS]}

    reasons = {c["id"]: (c["게이트"](v) if c["게이트"] else None) for c in CARDS}
    if all(reasons[c["id"]] for c in CARDS):
        # 셋 다 대상 밖이면 변환하지 않는다 — 쓸 데 없는 체질량지수 검사로
        # 다른 사유를 덮어쓰지 않게.
        return {"상태": "ineligible", "사유": None,
                "카드": [{"id": c["id"], "라벨": c["라벨"], "상태": "ineligible",
                         "사유": reasons[c["id"]], "입력": None, "숨김": None}
                        for c in CARDS]}

    try:
        row = _input_row(a, _checked_bmi(a, advice=BMI_ADVICE))
    except NotEligibleError as e:                       # 체질량지수 — 공통 조건이다
        return {"상태": "ineligible", "사유": str(e),
                "카드": [{"id": c["id"], "라벨": c["라벨"], "상태": "ineligible",
                         "사유": str(e), "입력": None, "숨김": None} for c in CARDS]}

    out = []
    for c in CARDS:
        reason = reasons[c["id"]]
        if reason:
            out.append({"id": c["id"], "라벨": c["라벨"], "상태": "ineligible",
                        "사유": reason, "입력": None, "숨김": None})
            continue
        card_input = row[c["입력"]]
        missing = [k for k in c["입력"] if card_input[k].isna().iloc[0] and k != "dm_family"]
        if missing:                                   # 3단계. 지금은 발동하지 않는다
            out.append({"id": c["id"], "라벨": c["라벨"], "상태": "uncomputable",
                        "사유": f"이 답으로는 계산할 수 없어요 (빈 칸: {missing})",
                        "입력": None, "숨김": None})
            continue
        # 안내는 **통과한 카드에만** 붙인다. 막힌 지질 카드에 "해마다 지질검사를
        # 받으세요" 를 붙이면 보여주지 않기로 한 것을 권하는 말이 된다.
        out.append({"id": c["id"], "라벨": c["라벨"], "상태": "ok", "사유": None,
                    "입력": card_input, "숨김": c["숨김"](v) if c["숨김"] else None,
                    "안내": c["안내"](v) if c["안내"] else None})

    return {"상태": "ok", "사유": None, "카드": out}


if __name__ == "__main__":
    import model as M

    pipe, _ = M.load()
    base_man = dict(age=52, sex="남", height_cm=172.0, weight_kg=78.0,
                dm_dx="없다",                       # 적용 대상 판정용 — 모델 입력 아님
                dm_family="없다", smoked_ever="있다", smoking_now="매일",
                htn_dx="있다", htn_med="복용", dyslip_dx="없다", dyslip_med=None,
                drink_freq="주2-3회", binge_freq="월1회")
    base_woman = {**base_man, "sex": "여", "pregnant": "아니오"}
    ok = bad = 0

    def chk(label, cond, note=""):
        global ok, bad
        if cond: ok += 1
        else:    bad += 1
        print(f"  {'✅' if cond else '❌'} {label} {note}")

    x = to_model(base_man)
    chk("11칸이 나온다", list(x.columns) == ELEVEN and len(x) == 1)
    chk("확률이 나온다", 0 < float(M.predict(pipe, x)[0]) < 1, f"{float(M.predict(pipe, x)[0]):.4f}")

    print("\n[나이 상한]")
    for age, want in [(79, 79.0), (80, 80.0), (83, 80.0), (120, 80.0)]:
        got = float(to_model({**base_man, "age": age}).age.iloc[0])
        chk(f"{age}세 → {want:g}", got == want, f"(실제 {got:g})")
    for age, kind in [(18, NotEligibleError), (0, InputError), (-5, InputError)]:
        try:
            to_model({**base_man, "age": age}); chk(f"{age}세는 막는다", False)
        except RejectionError as e:
            chk(f"{age}세는 막는다", isinstance(e, kind), f"({type(e).__name__})")

    print("\n[적용 대상 게이트 — cohort_mask() 의 사람 조건 셋]")
    should_block = [
        ("당뇨 진단 있음",   {**base_man, "dm_dx": "있다"}),
        ("당뇨 진단 불명",   {**base_man, "dm_dx": "모른다"}),
        ("임신 중",         {**base_woman, "pregnant": "예"}),
        ("임신 여부 불명",   {**base_woman, "pregnant": "모른다"}),
        ("19세 미만",       {**base_man, "age": 18}),
    ]
    for why, a in should_block:
        try:
            to_model(a); chk(f"{why} 를 막는다", False)
        except NotEligibleError:
            chk(f"{why} 를 막는다", True)
        except InputError:
            chk(f"{why} 를 막는다", False, "(입력오류로 잡혔다 — 되묻는 화면이 나온다)")

    should_accept = [("여성·임신 아님", base_woman),
              ("남성 — 임신을 묻지 않는다", {k: v for k, v in base_man.items()})]
    for why, a in should_accept:
        try:
            x = to_model(a)
            chk(f"{why} 은 통과", list(x.columns) == ELEVEN)
        except RejectionError as e:
            chk(f"{why} 은 통과", False, f"({type(e).__name__}: {e})")

    chk("남성에게 pregnant 가 없어도 된다", "pregnant" not in base_man)
    for field, val in [("dm_dx", "있을수도"), ("pregnant", "글쎄")]:
        a = {**base_woman, field: val}
        try:
            to_model(a); chk(f"{field}='{val}' 은 입력오류", False)
        except NotEligibleError:
            chk(f"{field}='{val}' 은 입력오류", False, "(적용대상아님으로 잡혔다)")
        except InputError:
            chk(f"{field}='{val}' 은 입력오류", True)

    print("\n[키·몸무게 — 막아야 하는 것]")
    for ht, wt, why in [(0, 70, "키 0"), (-170, 70, "키 음수"), (170, 0, "몸무게 0"),
                        (float("inf"), 70, "키 무한대"), (float("nan"), 70, "키 NaN"),
                        ("abc", 70, "글자"), (None, 70, "빈값"),
                        (True, 70, "키 True"), (170, True, "몸무게 True")]:
        try:
            to_model({**base_man, "height_cm": ht, "weight_kg": wt})
            chk(f"{why} 를 막는다", False, "← 통과했다")
        except InputError:
            chk(f"{why} 를 막는다", True)

    print("\n[키·몸무게 — 받아야 하는 것]")
    want = float(to_model({**base_man, "height_cm": 170.0, "weight_kg": 70.0}).bmi.iloc[0])
    got  = float(to_model({**base_man, "height_cm": "170", "weight_kg": "70"}).bmi.iloc[0])
    chk("문자열 '170' 은 170 과 같은 결과", got == want, f"{got:.4f}")

    print("\n[나이는 정수만]")
    for age, keep in [(52, True), (52.0, True), (52.5, False), (80.5, False)]:
        try:
            to_model({**base_man, "age": age}); chk(f"{age} → {'받는다' if keep else '막는다'}", keep)
        except InputError:
            chk(f"{age} → {'받는다' if keep else '막는다'}", not keep)
    try:
        to_model({**base_man, "age": True}); chk("나이 True 를 막는다", False)
    except InputError:
        chk("나이 True 를 막는다", True)

    print("\n[건너뛰기]")
    x = to_model({**base_man, "drink_freq": "전혀", "binge_freq": None})
    chk("음주 '전혀' → 7잔 묻지 않고 1", float(x.binge.iloc[0]) == 1.0
        and float(x.drink_week.iloc[0]) == 1.0)
    x = to_model({**base_man, "smoked_ever": "없다", "smoking_now": None})
    chk("'피운 적 없다' → 현재 묻지 않고 비흡연 0", float(x.smoking.iloc[0]) == 0.0)
    x = to_model({**base_man, "htn_dx": "없다", "htn_med": None})
    chk("고혈압 '없다' → 약 묻지 않고 0", float(x.htn_med.iloc[0]) == 0.0)

    print("\n[모름]")
    x = to_model({**base_man, "dm_family": "모른다", "smoked_ever": "모른다",
                  "smoking_now": "모른다", "drink_freq": "모른다", "binge_freq": "모른다"})
    chk("네 칸이 NaN 으로 남는다",
        all(np.isnan(float(x[c].iloc[0])) for c in ("dm_family", "smoking", "drink_week", "binge")))
    chk("prepare() 가 -1 로 바꾼다",
        all(float(M.prepare(x, ELEVEN)[c].iloc[0]) == -1.0
            for c in ("dm_family", "smoking", "drink_week", "binge")))
    chk("그래도 확률이 나온다", 0 < float(M.predict(pipe, x)[0]) < 1,
        f"{float(M.predict(pipe, x)[0]):.4f}")
    x = to_model({**base_man, "drink_freq": "모른다", "binge_freq": "주1회"})
    chk("음주 모름 + 7잔 응답도 받는다 (학습 표본에는 0명)",
        np.isnan(float(x.drink_week.iloc[0])) and float(x.binge.iloc[0]) == 4.0)

    print("\n[보기 밖의 답]")
    for field, val in [("sex", "남자"), ("drink_freq", "매일"), ("dm_family", "아마도")]:
        try:
            to_model({**base_man, field: val}); chk(f"{field}='{val}' 을 막는다", False)
        except InputError:
            chk(f"{field}='{val}' 을 막는다", True)

    # ══ v2 · 카드 셋 ═════════════════════════════════════════════════════
    # 계약 8절 「꼭 확인할 경우」를 그대로 옮긴다.
    print("\n[v2 등록]")
    chk("개수를 코드에 적지 않았다", len(CARDS) == 3, f"(지금 {len(CARDS)}장)")
    chk("순서가 후보 순위다", [c["id"] for c in CARDS] == ["dm", "lipid", "uric"])
    chk("라벨이 병 이름이 아니다",
        [c["라벨"] for c in CARDS] == ["혈당", "혈중 지질", "요산"])
    chk("지질만 입력이 9칸", [len(c["입력"]) for c in CARDS] == [11, 9, 11])
    chk("지질이 뺀 둘은 자기 정답이다",
        set(ELEVEN) - set(LIPID_INPUTS) == {"dyslip_dx", "dyslip_med"})
    import model_lipid as ML
    chk("지질 입력이 학습과 같은 9칸", LIPID_INPUTS == ML.NINE)

    def card_statuses(r):
        return {c["id"]: c["상태"] for c in r["카드"]}

    print("\n[v2 판정]")
    r = evaluate_cards(base_man)
    chk("아무 데도 안 걸리면 셋 다 ok",
        r["상태"] == "ok" and card_statuses(r) == {"dm": "ok", "lipid": "ok", "uric": "ok"})
    chk("ok 카드마다 자기 칸 수만큼 입력이 온다",
        [len(c["입력"].columns) for c in r["카드"]] == [11, 9, 11])
    chk("지질 입력에 dyslip_ 가 없다",
        not [k for k in r["카드"][1]["입력"].columns if k.startswith("dyslip")])

    r = evaluate_cards({**base_man, "dm_dx": "있다"})
    chk("당뇨 진단 → 당뇨만 막힌다",
        r["상태"] == "ok" and card_statuses(r) == {"dm": "ineligible", "lipid": "ok", "uric": "ok"})

    r = evaluate_cards({**base_man, "dm_dx": "모른다"})
    chk("당뇨 진단 모름 → 당뇨만 막힌다",
        r["상태"] == "ok" and card_statuses(r)["dm"] == "ineligible" and card_statuses(r)["uric"] == "ok")

    r = evaluate_cards({**base_man, "dyslip_dx": "있다", "dyslip_med": "안함"})
    chk("이상지질 진단 → 지질만 막힌다",
        card_statuses(r) == {"dm": "ok", "lipid": "ineligible", "uric": "ok"})
    chk("막힌 지질도 당뇨·요산의 입력은 산다",
        r["카드"][0]["입력"] is not None and r["카드"][2]["입력"] is not None)

    r = evaluate_cards({**base_man, "dyslip_dx": "있다", "dyslip_med": "복용"})
    chk("약을 드셔도 지질만 막힌다", card_statuses(r)["lipid"] == "ineligible")

    r = evaluate_cards({**base_man, "dm_dx": "있다", "dyslip_dx": "있다", "dyslip_med": "안함"})
    chk("둘이 막혀도 요산은 나온다",
        r["상태"] == "ok" and card_statuses(r)["uric"] == "ok")

    r = evaluate_cards({**base_man, "dm_dx": "있다", "dyslip_dx": "있다", "dyslip_med": "안함",
             "age": 18})
    chk("19세 미만은 셋 다 막고 사유가 하나다",
        r["상태"] == "ineligible" and r["사유"] and
        set(card_statuses(r).values()) == {"ineligible"})

    r = evaluate_cards({**base_woman, "pregnant": "예"})
    chk("임신은 셋 다 막는다",
        r["상태"] == "ineligible" and set(card_statuses(r).values()) == {"ineligible"})

    r = evaluate_cards({**base_man, "height_cm": 172.0, "weight_kg": 260.0})
    chk("체질량지수 밖은 셋 다 막는다",
        r["상태"] == "ineligible" and set(card_statuses(r).values()) == {"ineligible"})
    chk("그 사유에 당뇨 지침을 가리키지 않는다",
        "대한당뇨병학회" not in (r["사유"] or ""))

    print("\n[v2 요산 확률 숨김]")
    for age, should_hide in [(69, False), (70, True), (80, True)]:
        r = evaluate_cards({**base_woman, "age": age})
        hidden = r["카드"][2]["숨김"]
        chk(f"여성 {age}세 → {'숨긴다' if should_hide else '보여준다'}",
            bool(hidden) == should_hide)
        chk(f"  여성 {age}세도 입력·상태는 그대로", card_statuses(r)["uric"] == "ok" and
            r["카드"][2]["입력"] is not None)
    for age in (70, 80):
        r = evaluate_cards({**base_man, "age": age})
        chk(f"남성 {age}세는 숨기지 않는다", r["카드"][2]["숨김"] is None)
    r = evaluate_cards({**base_woman, "age": 75})
    chk("숨겨도 당뇨·지질 카드는 영향 없다",
        r["카드"][0]["숨김"] is None and r["카드"][1]["숨김"] is None)

    print("\n[v2 안내 — 당뇨 진단자의 지질 카드]")
    r = evaluate_cards({**base_man, "dm_dx": "있다"})
    chk("당뇨 진단이면 지질 카드에 안내가 붙는다",
        r["카드"][1].get("안내") == "dm_annual_lipid")
    chk("  그 사람의 당뇨 카드는 막힌다", card_statuses(r)["dm"] == "ineligible")
    chk("  막힌 당뇨 카드에는 안내가 없다", r["카드"][0].get("안내") is None)
    chk("  요산 카드에도 안내는 없다", r["카드"][2].get("안내") is None)
    chk("안내는 글자가 아니라 코드다",
        all("요" not in (c.get("안내") or "") for c in r["카드"]),
        "글자가 서버에 생기면 대본·화면과 세 군데가 된다")
    for answer, case in [("없다", "진단 없음"), ("모른다", "진단 모름")]:
        r = evaluate_cards({**base_man, "dm_dx": answer})
        chk(f"{case}이면 지질 카드에 안내가 없다", r["카드"][1].get("안내") is None)
    r = evaluate_cards({**base_man, "dm_dx": "있다", "dyslip_dx": "있다", "dyslip_med": "복용"})
    chk("지질 카드가 막히면 안내도 붙지 않는다",
        card_statuses(r)["lipid"] == "ineligible" and r["카드"][1].get("안내") is None,
        "보여주지 않기로 한 것을 권하는 말이 된다")

    print("\n[v2 전역 400 — 카드별로 가르지 않는다]")
    for field, val in [("sex", "남자"), ("dm_dx", "글쎄"), ("dyslip_dx", "모른다"),
                       ("dyslip_med", "모른다"), ("age", "쉰둘")]:
        try:
            evaluate_cards({**base_man, "dyslip_dx": "있다", field: val})
            chk(f"{field}='{val}' 은 요청 전체를 거절", False)
        except InputError:
            chk(f"{field}='{val}' 은 요청 전체를 거절", True)

    print("\n[v2 가 옛 경로를 건드리지 않았나]")
    chk("to_model 은 여전히 11칸", list(to_model(base_man).columns) == ELEVEN)
    try:
        to_model({**base_man, "dyslip_dx": "있다", "dyslip_med": "안함"})
        chk("옛 경로는 이상지질 진단을 막지 않는다", True)
    except RejectionError:
        chk("옛 경로는 이상지질 진단을 막지 않는다", False)

    print(f"\n{ok}/{ok + bad} 통과")
    sys.exit(1 if bad else 0)

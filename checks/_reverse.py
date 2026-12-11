"""원자료 한 줄 → 앱의 답 한 벌. **검산 전용이다.**

앱이 하는 일의 역방향이다. 검산 스크립트 둘이 같은 규칙을 쓰므로 한 곳에 둔다 —
베껴 쓰면 규칙이 바뀔 때 한쪽만 고쳐질 수 있다.

이 파일은 실행하지 않는다. 최상위에서 아무 일도 하지 않으므로 import 해도
다른 검산이 돌아버리지 않는다.
"""
import sys, pathlib
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "prep"))
import features as F                                      # noqa: E402
import app_input as A                                     # noqa: E402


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


def dm_diagnosis(raw):
    """당뇨 진단 세 문항(DE1_dg·DE1_31·DE1_32) → 앱의 한 칸.

    `cohort_mask()` 와 같은 규칙이다. 하나라도 '예' 면 있다, 셋 다 0·8 이면 없다,
    그 밖(9·빈칸)이면 모른다. 앱이 한 칸으로 묻는 이유는 사용자가 '진단은 안
    받았지만 당뇨약을 먹는다' 를 구분해 답할 이유가 없기 때문이다 — 셋 중 하나라도
    해당하면 대상이 아니다.
    """
    v = [float(raw.de1_dg), float(raw.de1_31), float(raw.de1_32)]
    if any(x == 1.0 for x in v):               return "있다"
    if all(x in (0.0, 8.0) for x in v):        return "없다"
    return "모른다"


def as_answers(raw, fam):
    """원자료 한 줄 → 앱 답 한 벌. fam 은 `build()` 가 만든 가족력 값이다."""
    return dict(
        age=float(raw.age), sex="남" if raw.sex == 1 else "여",
        # 적용 대상 판정용 두 칸. 대상자는 정의상 전원 "없다"·"아니오" 다 —
        # 그래서 이 대조는 "9,124명 전원이 게이트를 통과한다" 도 함께 확인한다.
        dm_dx=dm_diagnosis(raw), pregnant="아니오" if pd.isna(raw.he_dprg) else "예",
        height_cm=float(raw.he_ht), weight_kg=float(raw.he_wt),
        dm_family=FAM_BACK.get(fam, "모른다"),
        smoked_ever=EVER_BACK[float(raw.bs1_1)],
        smoking_now=NOW_BACK[float(raw.bs3_1)],
        htn_dx=DX_BACK[float(raw.di1_dg)], htn_med=MED_BACK[float(raw.di1_2)],
        dyslip_dx=DX_BACK[float(raw.di2_dg)], dyslip_med=MED_BACK[float(raw.di2_2)],
        drink_freq=DRINK_BACK[float(raw.bd1_11)], binge_freq=BINGE_BACK[float(raw.bd2_31)],
    )


def gate_answers(raw):
    """게이트가 묻는 네 칸만. 모델 입력은 만들지 않으므로, 키·몸무게가 비어
    있거나 보기 밖의 흡연 코드가 있는 사람에게도 쓸 수 있다 — 대상에서
    빠진 사람을 검사할 때 필요하다."""
    return dict(age=float(raw.age), sex="남" if raw.sex == 1 else "여",
                dm_dx=dm_diagnosis(raw),
                pregnant="아니오" if pd.isna(raw.he_dprg) else "예")

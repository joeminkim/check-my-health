"""결과지 사진 예측 — 세 대상의 사람·정답·입력 (정의: docs/photo_targets.md).

자료: 2022–23년 + 2024년 학습 절반. 읽기는 prep/data_dev24.py 만 거친다
(2024년 test 조사구는 그 안에서 읽은 바로 다음 줄에 버린다).

대상(target)
  hba1c  당화혈색소 >= 6.1  (공복 8시간 이상 · 공복혈당 < 110 · 당뇨 진단·치료 없음)
  uric   요산 >= 7.0
  acr    알부민/크레아티닌비 >= 30 mg/g  (생리 중 제외)
공통: 19세 이상 · 임신 중 아님 · 입력 B(11개) + 나이·성별이 모두 있음.

입력
  B    결과지에 늘 있는 11개 + 나이·성별
  A    B + 총콜레스테롤·HDL·중성지방 (LDL 은 쓰지 않는다 — 결과지 LDL 은 계산값)
  age_sex  비교 기준
요단백은 국가검진 판정 3단계로 묶는다: 0 정상(−) · 1 경계(±) · 2 질환의심(+ 이상).
"""
import numpy as np
import pandas as pd

import data as D
import data_dev24 as DD

TARGETS = ("hba1c", "uric", "acr")
CUT = {"hba1c": 6.1, "uric": 7.0, "acr": 30.0}
GLU_MAX = 110                                  # 당화혈색소 대상: 공복혈당 110 미만만

LABS_B = ["glu", "ast", "alt", "hb", "crea", "sbp", "dbp", "ht", "wt", "wc"]
LIPIDS = ["chol", "hdl", "tg"]
RAW = {"glu": "he_glu", "ast": "he_ast", "alt": "he_alt", "hb": "he_hb", "crea": "he_crea",
       "sbp": "he_sbp", "dbp": "he_dbp", "ht": "he_ht", "wt": "he_wt", "wc": "he_wc",
       "chol": "he_chol", "hdl": "he_hdl_st2", "tg": "he_tg"}
# 오른쪽 꼬리가 긴 검사값은 로그로 넣는다. 결과를 보기 전에 정했다 (원자료 범위: AST 8–722, ALT 5–861,
# 중성지방 18–3367, 크레아티닌 0.33–10.19 — docs/data_dictionary.csv).
LOG = ["ast", "alt", "tg", "crea"]

INPUTS = {
    "age_sex": ["age", "male"],
    "B": ["age", "male"] + LABS_B + ["upro"],
    "A": ["age", "male"] + LABS_B + LIPIDS + ["upro"],
}
UPRO_LEVELS = [0, 1, 2]

# 첫 실행(2026-12-21)에서 센 (대상, 양성). 정의를 실수로 바꾸면 여기서 멈춘다.
EXPECT = {
    ("hba1c", "B"): {2022: (3590, 122), 2023: (4099, 106), 2024: (1997, 60)},
    ("hba1c", "A"): {2022: (3590, 122), 2023: (4099, 106), 2024: (1997, 60)},
    ("uric", "B"): {2022: (4705, 462), 2023: (5360, 471), 2024: (2685, 233)},
    ("uric", "A"): {2022: (4705, 462), 2023: (5360, 471), 2024: (2685, 233)},
    ("acr", "B"): {2022: (4562, 308), 2023: (5178, 369), 2024: (2599, 190)},
    ("acr", "A"): {2022: (4562, 308), 2023: (5178, 369), 2024: (2599, 190)},
}


def _text(s):
    return s.map(lambda v: v.decode() if isinstance(v, bytes) else v)


def features(d):
    """원자료 → 입력 열. 행 순서는 그대로."""
    X = pd.DataFrame(index=d.index)
    X["age"] = d.age.astype(float)
    X["male"] = (d.sex == 1).astype(float).where(d.sex.notna())
    for k, c in RAW.items():
        X[k] = np.log(d[c]) if k in LOG else d[c].astype(float)
    X["upro"] = d.he_upro.clip(upper=2).where(d.he_upro.isin([0, 1, 2, 3, 4, 5]))
    return X


def acr(d):
    """(ACR, 판정 가능 여부). 요알부민이 하한(<3.0) 밑이면 3.0 으로 놓고 30 미만이 확실할 때만 음성."""
    etc = _text(d.he_ualb_etc)
    alb = d.he_ualb.copy()
    low, high = etc == "<3.0", etc == ">4400.0"
    alb[low], alb[high] = 3.0, 4400.0
    r = alb * 100 / d.he_ucrea
    decidable = r.notna() & ~(low & (r >= CUT["acr"]))
    return r, decidable


def masks(d):
    """대상별 사람 조건(입력 조건 제외)과 정답."""
    base = (d.age >= 19) & d.he_dprg.isna()
    dx_known = d[D.DX].isin(D.OK_DX).all(axis=1)
    dm_dx = (d[D.DX] == 1).any(axis=1)
    r, ok = acr(d)
    m = {
        "hba1c": base & d.he_fst.notna() & (d.he_fst >= 8) & (d.he_glu < GLU_MAX)
                 & dx_known & ~dm_dx & d.he_hba1c.notna(),
        "uric": base & d.he_uacid.notna(),
        "acr": base & (d.he_mens != 1) & ok,
    }
    y = {"hba1c": d.he_hba1c >= CUT["hba1c"], "uric": d.he_uacid >= CUT["uric"], "acr": r >= CUT["acr"]}
    return m, y


def load():
    """2022–23 + 2024 학습 절반 원자료."""
    return DD.load()


def cohort(target, d=None, need="B"):
    """(원자료 행, 입력 X, 정답 y, 연도, 조사구). need='A' 면 지질 3개도 있어야 한다."""
    d = load() if d is None else d
    m, y = masks(d)
    X = features(d)
    keep = m[target] & X[INPUTS[need]].notna().all(axis=1)
    out = d[keep].reset_index(drop=True)
    yy = y[target][keep].astype(int).to_numpy()
    year = out.year.astype(int).to_numpy()
    psu = np.array([f"{a}_{b}" for a, b in zip(year, _text(out.psu))])
    want = EXPECT.get((target, need))
    if want is not None:
        got = {yr: (int((year == yr).sum()), int(yy[year == yr].sum())) for yr in (2022, 2023, 2024)}
        if got != want:
            raise RuntimeError(f"{target}/{need} 인원이 기대와 다르다: {got} ≠ {want}")
    return out, X[keep].reset_index(drop=True), yy, year, psu

"""자료를 읽고 분석 대상과 정답을 만든다.

같은 코드가 노트북 셋과 검산 스크립트에 흩어져 있었다. 한 곳에 모아 두면
조건을 고칠 때 한 번만 고치면 되고, **연도를 확인하는 장치를 한 번만 넣어도
모두가 보호받는다.**

왜 연도를 확인해야 하는가
    2024년 자료는 마지막 평가에서만 읽는다(docs/test_set_policy.md). 읽는 함수
    하나를 거치게 하고 거기서 연도 집합을 확인하면, **그 함수를 쓰는 모두가
    보호받는다.** 검산을 쓰는 쪽에 두면 빠뜨리는 사람이 생긴다.
"""

import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
import pandas as pd

ROOT  = Path(__file__).resolve().parent.parent
RAW   = str(ROOT / "data/raw/hn{y}_all.sas7bdat")
YEARS = (22, 23)                      # 2024년은 마지막 평가에서만 읽는다
DEV_YEARS = {2022, 2023}              # 개발에 쓸 수 있는 연도. YEARS 와 따로 적는다

# YEARS 를 고쳐도 이 줄에서 막힌다. 기대값을 YEARS 에서 만들면 함께 바뀌어 검산이 안 된다.
#
# **assert 를 쓰지 않는다.** `python -O` 는 assert 를 통째로 지운다. 그러면 이
# 프로젝트에서 제일 센 규칙(2024년은 마지막 평가에서만 읽는다)이 **플래그 하나로
# 사라진다.** 그리고 -O 는 실제로 쓰고 있다 — 모델 로드 검산을 -O 로도 돌린다.
# 지켜야 하는 것은 assert 가 아니라 raise 로 막는다.
if not {2000 + y for y in YEARS} <= DEV_YEARS:
    raise RuntimeError(
        f"개발 중에는 {sorted(DEV_YEARS)} 만 읽는다 — YEARS={YEARS} 는 안 된다. "
        "2024년은 docs/test_set_policy.md 에 따라 최종 평가에서만 읽는다")

# 분석 대상을 가르는 조건 — eda/01_attrition.ipynb 의 흐름과 같다
OK_DX = [0, 1, 8]                     # 아니오 / 예 / 비해당
DX    = ["de1_dg", "de1_31", "de1_32"]

# 정답 — 2025년 대한당뇨병학회 합의문 권고 4-2 의 하한 (D-034)
GLU_CUT, A1C_CUT = 110, 6.1

# 기대값. 조건이나 기준을 실수로 바꾸면 여기서 멈춘다.
EXPECT = {2022: (4418, 630), 2023: (4838, 612)}      # (대상, 양성)


def load():
    """2022·2023년 원자료를 읽는다.

    캐시(parquet)를 두지 않는다. 두 파일을 합쳐 0.2초면 읽히므로 캐시가 버는
    시간이 없고, **수정 시각을 비교하는 숨은 경로만 늘린다.** 캐시가 원자료보다
    새로우면 원자료를 안 읽으므로, 캐시가 잘못 만들어져 있어도 드러나지 않는다.

    인코딩을 지정하지 않는다. `encoding="cp949"` 로 읽으면 **2022년 파일이
    UnicodeDecodeError 로 깨진다.** 문자형 열은 bytes 로 남지만 대상·정답·입력은
    모두 숫자 열이라 문제가 없다.
    """
    frames = []
    for y in YEARS:
        t = pd.read_sas(RAW.format(y=y), format="sas7bdat")
        t.columns = [c.lower() for c in t.columns]
        t["year"] = 2000 + y
        frames.append(t)
    d = pd.concat(frames, ignore_index=True)

    years = set(d.year.unique())
    if not years <= DEV_YEARS:            # assert 금지 — 위와 같은 이유로 -O 에서 사라진다
        raise RuntimeError(
            f"읽은 연도가 {sorted(years)} 다 — {sorted(DEV_YEARS)} 안에 있어야 한다")
    return d


def cohort_mask(d):
    """분석 대상 9,256명을 고르는 마스크.

    질병관리청이 공표한 당뇨 판정 결과와 **사람 단위로** 같은지 확인한다.
    조건을 베껴 적다가 어긋나면 여기서 멈춘다.
    """
    m = ((d.age >= 19)                                  # 성인만
         & d.he_dprg.isna()                             # 임신 중이 아님
         & d[DX].isin(OK_DX).all(axis=1)                # 진단 여부를 알 수 있음
         & ~((d.de1_dg == 1) | (d.de1_31 == 1) | (d.de1_32 == 1))   # 진단받지 않음
         & d.he_fst.notna()                             # 채혈을 받았음
         & (d.he_fst >= 8)                              # 공복 8시간을 지켰음
         & d.he_hba1c.notna())                          # 당화혈색소가 측정됨
    official = (d.he_dm_hba1c.isin([1, 2, 3])
                & ~((d.de1_dg == 1) | (d.de1_31 == 1) | (d.de1_32 == 1)))
    assert (m == official).all(), "분석 대상이 공표 판정 결과와 다르다"
    return m


def target(d):
    """양성 — 공복혈당 110 이상 또는 당화혈색소 6.1 이상. 하나만 넘어도 양성."""
    return ((d.he_glu >= GLU_CUT) | (d.he_hba1c >= A1C_CUT)).astype(int)


def load_cohort():
    """분석 대상과 정답을 함께 돌려준다. 연도별 인원까지 확인한다.

    대상자 수만 보면 정답 기준이 바뀐 것을 놓친다 — 기준을 110에서 111로
    바꾸면 대상자는 그대로이고 양성만 줄어든다. 그래서 둘 다 확인한다.
    """
    d = load()
    c = d[cohort_mask(d)].copy()
    y = target(c)
    for year, (n_want, pos_want) in EXPECT.items():
        n, p = int((c.year == year).sum()), int(y[c.year == year].sum())
        assert (n, p) == (n_want, pos_want), \
            f"{year}년 대상 {n:,}명·양성 {p:,}명 — {n_want:,}·{pos_want:,} 여야 한다"
    return c, y

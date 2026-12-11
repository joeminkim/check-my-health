"""자료를 읽고 분석 대상과 정답을 만든다.

같은 코드가 노트북 셋과 검산 스크립트에 흩어져 있었다. 한 곳에 모아 두면
조건을 고칠 때 한 번만 고치면 되고, **연도를 확인하는 장치를 한 번만 넣어도
모두가 보호받는다.**

왜 연도를 확인해야 하는가
    2024년 자료는 마지막 평가에서만 읽는다(docs/test_set_policy.md). 그런데
    캐시 파일(data/interim/hn2223.parquet)을 곧바로 읽으면, 누군가 그 파일을
    2024년을 포함해 다시 만들었을 때 **아무것도 멈추지 않는다.** 그래서 읽은
    뒤에 연도 집합을 확인한다.
"""

import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
import pandas as pd

ROOT  = Path(__file__).resolve().parent.parent
RAW   = str(ROOT / "data/raw/hn{y}_all.sas7bdat")
CACHE = ROOT / "data/interim/hn2223.parquet"
YEARS = (22, 23)                      # 2024년은 마지막 평가에서만 읽는다

# 분석 대상을 가르는 조건 — eda/01_attrition.ipynb 의 흐름과 같다
OK_DX = [0, 1, 8]                     # 아니오 / 예 / 비해당
DX    = ["de1_dg", "de1_31", "de1_32"]

# 정답 — 2025년 대한당뇨병학회 합의문 권고 4-2 의 하한 (D-034)
GLU_CUT, A1C_CUT = 110, 6.1

# 기대값. 조건이나 기준을 실수로 바꾸면 여기서 멈춘다.
EXPECT = {2022: (4418, 630), 2023: (4838, 612)}      # (대상, 양성)


def load():
    """2022·2023년 자료를 읽는다. 캐시가 원자료보다 오래됐으면 다시 읽는다."""
    src = max(os.path.getmtime(RAW.format(y=y)) for y in YEARS)
    if CACHE.exists() and CACHE.stat().st_mtime > src:
        d = pd.read_parquet(CACHE)
    else:
        frames = []
        for y in YEARS:
            t = pd.read_sas(RAW.format(y=y), encoding="cp949")
            t.columns = [c.lower() for c in t.columns]
            t["year"] = 2000 + y
            frames.append(t)
        d = pd.concat(frames, ignore_index=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        d.to_parquet(CACHE)

    d.columns = [c.lower() for c in d.columns]
    years = set(d.year.unique())
    want  = {2000 + y for y in YEARS}
    assert years == want, f"연도가 {sorted(years)} 다 — {sorted(want)} 여야 한다"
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

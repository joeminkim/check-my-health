"""2022–23년 + **2024년 학습 절반**을 읽어 분석 대상과 정답을 만든다.

prep/data.py 는 그대로 둔다 (2022–23년만, 기존 모델·검산이 쓴다). 이 파일은 그 위에
2024년 학습 절반만 더한다. 대상자 조건과 정답은 data.py 의 함수를 그대로 쓴다.

test 절반을 막는 법 (docs/test_set_policy.md "설계 변경" 절)
  1. 분할 목록의 SHA-256 이 정책 문서에 적은 값과 같아야 읽는다.
  2. 2024년 파일을 읽은 **바로 다음 줄에서** 학습 조사구만 남긴다. 대상자 고르기,
     정답 만들기, 결측 처리 어느 것도 test 행을 보지 않는다.
     (pd.read_sas 는 파일 전체를 해독하므로 test 값도 잠깐 메모리에 있다 — 내보내지 않는다.)
  3. 남은 조사구가 목록의 학습 쪽과 정확히 같은지 확인한다.
  막는 곳은 assert 가 아니라 raise 다 — `python -O` 가 assert 를 지운다.
"""
import hashlib

import pandas as pd

import data as D

SPLIT = D.ROOT / "data/interim/hn24_split.csv"
SPLIT_SHA256 = "26b7ec1cef35c37b56f34c4ff7baafa316f7f1491a2696745ecbbaea5c59890e"   # 정책 문서와 같은 값

# 2024년 학습 절반의 (대상, 양성). 2026-12-15 첫 실행에서 센 값 — 조건이 바뀌면 멈춘다.
EXPECT_24 = (2392, 342)


def _psu(s):
    return s.map(lambda v: v.decode("ascii") if isinstance(v, bytes) else str(v))


def train_psus():
    """분할 목록에서 학습 조사구만. 해시가 다르면 멈춘다."""
    sha = hashlib.sha256(SPLIT.read_bytes()).hexdigest()
    if sha != SPLIT_SHA256:
        raise RuntimeError(f"{SPLIT} 해시가 정책 문서와 다르다 ({sha[:12]}…) — 목록이 바뀌었다")
    s = pd.read_csv(SPLIT)
    return set(s.psu[s.side == "train"]), set(s.psu[s.side == "test"])


def load_2024_train():
    """2024년 원자료에서 학습 조사구의 행만 돌려준다."""
    train, test = train_psus()
    d = pd.read_sas(D.RAW.format(y=24), format="sas7bdat")
    d.columns = [c.lower() for c in d.columns]
    d["psu"] = _psu(d.psu)
    unknown = set(d.psu) - train - test
    d = d[d.psu.isin(train)].reset_index(drop=True)        # ← test 행은 여기서 버린다
    if unknown:
        raise RuntimeError(f"분할 목록에 없는 조사구: {sorted(unknown)[:5]}")
    if set(d.psu) & test or set(d.psu) != train:
        raise RuntimeError("남은 조사구가 목록의 학습 쪽과 다르다")
    d["year"] = 2024
    return d


def load():
    """2022–23년(data.load) + 2024년 학습 절반."""
    old = D.load()
    old["psu"] = _psu(old.psu)
    return pd.concat([old, load_2024_train()], ignore_index=True)


def load_cohort():
    """분석 대상과 정답. 2022·2023년은 data.py 의 기대값으로, 2024년은 EXPECT_24 로 확인한다."""
    d = load()
    c = d[D.cohort_mask(d)].copy()
    y = D.target(c)
    want = dict(D.EXPECT)
    if EXPECT_24 is not None:
        want[2024] = EXPECT_24
    for year, (n_want, pos_want) in want.items():
        n, p = int((c.year == year).sum()), int(y[c.year == year].sum())
        if (n, p) != (n_want, pos_want):
            raise RuntimeError(f"{year}년 대상 {n:,}명·양성 {p:,}명 — {n_want:,}·{pos_want:,} 여야 한다")
    return c, y

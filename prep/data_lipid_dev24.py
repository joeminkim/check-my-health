"""이상지질혈증 — 2022–23년 + **2024년 학습 절반**.

`data_dev24.py` 가 당뇨에 한 일을 지질에 한다. 읽는 통로는 그 파일을 그대로 쓰고,
대상자 조건과 정답은 `data_lipid.py` 의 것을 그대로 쓴다. **둘 다 복사하지 않는다.**

test 절반은 `data_dev24.load_2024_train()` 안에서 버려진다 — 분할 목록의 SHA-256 을
정책 문서 값과 대조한 뒤, 2024년 파일을 읽은 **바로 다음 줄에서** 학습 조사구만
남긴다. 이 파일은 2024년 경로를 직접 적지 않는다.

학습 절반의 인원·양성은 **봐도 된다** (docs/test_set_policy.md "학습 절반 읽기").
test 절반은 인원도 양성도 보지 않는다 — 지질 대상자를 세려면 `cohort_mask()` 가
혈액 수치와 공표 판정을 대조하므로, 세는 것만으로도 봉인이 깨진다.

실행:  python3 prep/data_lipid_dev24.py      연도별 인원과 양성 수를 센다
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import data_dev24 as V                                        # noqa: E402
import data_lipid as L                                        # noqa: E402

# 2024년 학습 절반의 (대상, 양성). 첫 실행에서 센 뒤 여기에 박는다 — 조건이 바뀌면 멈춘다.
# 당뇨의 `data_dev24.EXPECT_24` 와 같은 자리다.
EXPECT_24: tuple[int, int] | None = (1761, 474)      # 2026-12-19 첫 실행에서 셈

# 2022·2023년은 data_lipid 의 기대값 그대로 쓴다.
EXPECT = dict(L.EXPECT)


def load_cohort():
    """2022–23 + 2024년 학습 절반의 지질 대상자와 정답."""
    expect = dict(EXPECT)
    if EXPECT_24 is not None:
        expect[2024] = EXPECT_24
    return L.load_cohort(loader=V.load, expect=expect)


def demo():
    c, y = load_cohort()
    print(f"대상 {len(c):,}명 · 양성 {int(y.sum()):,}명 ({y.mean()*100:.1f}%)")
    for year in sorted(c.year.unique()):
        k = c.year == year
        print(f"  {year}년  {int(k.sum()):,}명 · 양성 {int(y[k].sum()):,}명")
    print(f"  조사구 {c.psu.nunique():,}개")
    if EXPECT_24 is None:
        got = (int((c.year == 2024).sum()), int(y[c.year == 2024].sum()))
        print(f"\nEXPECT_24 가 비어 있다 — 이 파일에 {got} 를 박아 둘 것")


if __name__ == "__main__":
    demo()

"""이상지질혈증 — 분석 대상과 정답.

`prep/data.py`(당뇨)는 건드리지 않는다. 두 타깃을 한 파일에서 갈아끼우게 만들면
대상자 조건과 멈춤장치가 섞여 어느 쪽을 지키는 장치인지 읽을 수 없게 된다.
원자료 읽기(`load()`)와 **연도 확인**만 가져다 쓴다.

정답은 한국지질동맥경화학회 『이상지질혈증 진료지침 제5판』(2022-11-30) 표 2-1
"한국인의 이상지질혈증 분류 기준"의 **높음·낮음** 칸이다. 네 축 중 하나라도 넘으면 양성.
HDL 은 남녀 공통 40 미만이다 — 성별로 다른 기준을 쓰지 않는다.

지침이 표 2-1 바로 위에 달아 둔 단서를 그대로 옮긴다.
    "아래 분류기준은 개인별 죽상경화성 심혈관질환 위험도를 감안하지 않은 것으로
     지질 수치만으로 분류한 것이기에, 치료의 근거나 목표로 사용하지 않는다."
이 모델이 맞히는 것은 질병이 아니라 **한 번 재면 기준을 벗어나는가**다.

조심한 것 셋
  ① **결측이 조용히 음성이 된다.** `NaN >= 240` 은 거짓이므로, OR 로 묶은 정답에서
     안 잰 축은 정상과 구별되지 않는다. 양성은 한 축만 넘어도 확정되지만
     음성은 **네 축을 다 재고 넷 다 정상**이어야 한다. 그래서 네 축 전부에
     `notna()` 를 건다 (코덱스 지적, 2026-12-18).
  ② **비해당과 무응답은 다르다.** `di2_dg` 의 8 은 소아·청소년, 9 는 모름·무응답이다.
     9 는 진단 여부를 알 수 없으므로 대상에서 뺀다 — 당뇨의 `OK_DX` 와 같은 처리.
  ③ **공복 12시간.** 지침이 중성지방에 12시간 이상 금식을 요구한다(9시간이 하한).
     8시간으로 재면 식후 영향으로 중성지방이 올라가 양성이 부푼다.
     12시간으로 잡으면 공표 변수 `he_htg`(분모 12시간)와 결측 없이 대조할 수 있다.

**당뇨 진단자는 빼지 않는다.** 지질약을 먹는 사람은 `di2_dg` 로 이미 빠지고,
당뇨가 있으면서 지질약을 안 먹는 사람은 예측 대상에 남아도 된다.
"""

import data as D          # 원자료 읽기와 연도 확인을 그대로 쓴다. load() 안에 들어 있다

# 정답 — 진료지침 제5판 표 2-1 의 높음(TC·TG·LDL)·낮음(HDL)
TC_CUT, TG_CUT, LDL_CUT, HDL_CUT = 240, 200, 160, 40

# LDL 은 직접법을 쓴다. 계산식(Friedewald) 값은 공개 자료에 없고, 지침도
# 중성지방 400 이하에서도 직접측정법을 권한다.
LAB = ["he_chol", "he_tg", "he_ldl_drct", "he_hdl_st2"]

FST_MIN = 12                          # 공복 시간 하한 (지침이 중성지방에 요구)
OK_DX   = [0, 8]                      # 없음 / 비해당(소아·청소년). 1(있음)·9(무응답)는 뺀다
MED_YES = [1, 2, 3, 4]                # di2_2 복용 보기. 5 는 '복용하지 않음'

# 기대값. 조건이나 기준을 실수로 바꾸면 load_cohort() 가 멈춘다.
# 2026-12-18 첫 실행에서 센 값. (대상, 양성)
EXPECT = {2022: (3468, 1005), 2023: (3623, 992)}


def cohort_mask(d):
    """분석 대상을 고르는 마스크.

    공표 변수 둘과 **사람 단위로** 대조한다. 당뇨의 `he_dm_hba1c` 대조와 같은 자리다.
    네 축 복합 기준에 대응하는 공표 판정은 없으므로 두 축(총콜레스테롤·중성지방)만
    막힌다. 저HDL·고LDL 축은 이 대조로 못 잡는다 — `EXPECT` 가 맡는다.
    """
    m = ((d.age >= 19)                                  # 성인만
         & d.he_dprg.isna()                             # 임신 중이 아님 (지질이 크게 바뀐다)
         & d.di2_dg.isin(OK_DX)                         # 이상지질 진단 여부를 알 수 있고, 없음
         & ~d.di2_2.isin(MED_YES)                       # 지질약을 먹고 있지 않음
         & d.he_fst.notna()
         & (d.he_fst >= FST_MIN)                        # 공복 12시간
         & d[LAB].notna().all(axis=1))                  # 네 축을 모두 쟀음 — ①

    c = d[m]
    # 약 복용자를 뺐으므로 공표 고콜레스테롤혈증은 총콜레스테롤 기준과 같아야 한다.
    # (분자 = 총콜레스테롤 240 이상 **또는 콜레스테롤강하제 복용**)
    bad = int((c.he_hchol != (c.he_chol >= TC_CUT).astype(float)).sum())
    if bad:                                             # assert 금지 — -O 에서 사라진다
        raise RuntimeError(f"공표 고콜레스테롤혈증 판정과 {bad}명 다르다")
    # 공표 고중성지방혈증의 분모가 12시간 공복이라 대상 전원에 값이 있어야 한다.
    bad = int((c.he_htg != (c.he_tg >= TG_CUT).astype(float)).sum())
    if bad:
        raise RuntimeError(f"공표 고중성지방혈증 판정과 {bad}명 다르다")
    return m


def axes(d):
    """축별 양성 여부 네 열. 정답과 단독 양성 집계가 같은 규칙을 쓰게 한다."""
    import pandas as pd
    return pd.DataFrame({
        "tc":  d.he_chol      >= TC_CUT,
        "tg":  d.he_tg        >= TG_CUT,
        "ldl": d.he_ldl_drct  >= LDL_CUT,
        "hdl": d.he_hdl_st2   <  HDL_CUT,
    }, index=d.index)


def target(d):
    """양성 — 네 축 중 하나라도 기준을 벗어나면 1."""
    return axes(d).any(axis=1).astype(int)


def load_cohort(loader=None, expect=None):
    """분석 대상과 정답을 함께 돌려준다. 연도별 인원과 양성 수까지 확인한다.

    `loader` 로 원자료를 어디서 읽을지 바꾼다. 기본은 `data.load`(2022–23년)이고,
    `data_dev24.load` 를 주면 2024년 학습 절반이 더해진다 — test 절반은 그 안에서
    버려진다. **2024년 경로를 여기 적지 않는 이유**는 정책이 경로를 쓸 수 있는 파일을
    못 박아 두었기 때문이다 (docs/test_set_policy.md "실수를 막는 방법").
    """
    d = (loader or D.load)()                            # 연도 확인은 load() 안에서 한다
    c = d[cohort_mask(d)].copy()
    y = target(c)
    expect = EXPECT if expect is None else expect
    if expect is not None:
        for year, (n_want, pos_want) in expect.items():
            n, p = int((c.year == year).sum()), int(y[c.year == year].sum())
            if (n, p) != (n_want, pos_want):            # assert 금지 — -O 에서 사라진다
                raise RuntimeError(
                    f"{year}년 대상 {n:,}명·양성 {p:,}명 — {n_want:,}·{pos_want:,} 여야 한다")
    return c, y


def demo():
    """검산 겸 첫 집계. `python3 prep/data_lipid.py` 로 돌린다.

    세는 것은 축별 양성이 아니라 **그 축만으로 양성이 된 인원**이다. 저HDL 이 흔해도
    대부분 다른 축과 겹치면 저HDL 단독 양성은 적고, 그러면 축을 따로 볼 이유가 없다.
    """
    c, y = load_cohort()
    a = axes(c)
    n_ax = a.sum(axis=1)

    print(f"대상 {len(c):,}명 · 양성 {int(y.sum()):,}명 ({y.mean()*100:.1f}%)")
    for year in sorted(c.year.unique()):
        k = c.year == year
        print(f"  {year}년  {int(k.sum()):,}명 · 양성 {int(y[k].sum()):,}명")

    print("\n축별 (양성 / 단독 양성)")
    for v, label in [("tc", "총콜레스테롤 ≥240"), ("tg", "중성지방 ≥200"),
                     ("ldl", "LDL ≥160"), ("hdl", "HDL <40")]:
        alone = int((a[v] & (n_ax == 1)).sum())
        print(f"  {label:<18} {int(a[v].sum()):>5,}명 / 단독 {alone:>5,}명")

    print("\n걸린 축 수")
    for k in range(1, 5):
        print(f"  {k}축  {int((n_ax == k).sum()):>5,}명")

    print("\n성별 단독 양성 (남 / 여)")
    male = c.sex == 1
    for v in ["tc", "tg", "ldl", "hdl"]:
        al = a[v] & (n_ax == 1)
        print(f"  {v:<4} {int((al & male).sum()):>5,} / {int((al & ~male).sum()):>5,}")

    assert y.isin([0, 1]).all()
    assert (a.any(axis=1) == (y == 1)).all(), "축 합집합과 정답이 다르다"
    assert c[LAB].notna().all().all(), "대상에 측정 결측이 남았다"
    assert (c.he_fst >= FST_MIN).all(), "공복 12시간 미만이 남았다"
    print("\n✅ 정답·결측·공복 조건 일치")


if __name__ == "__main__":
    demo()

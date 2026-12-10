"""검산: 지침서 SAS 코드(I·II장 원문 정리본 표 18–20)를 그대로 옮겨 공개 파생변수와 결측까지 비교한다.
결과와 해석: docs/knhanes_guide_notes.md 5-3절. 실행: python_modeling 폴더에서 python checks/reproduce_derived.py

읽는 범위: 2022·2023년만 (docs/test_set_policy.md). 2024년을 읽던 줄은 아래에 주석으로 남겨 뒀다.

2026-12-09 기준 예상 출력: 9개 변수 모두 "불일치 0"
  sm_presnt · dr_month · pa_aerobic · HE_BMI · HE_obe · HE_HCHOL · HE_HTG · HE_DM_HbA1c · HE_HP

guide_notes.md 5-3절의 "3년 합계" 수치(HE_DM_HbA1c 1,323명 더 분류됨, HE_obe 2,904건 불일치 등)는
2024년을 포함해 돌렸을 때의 값이다. 지금은 22·23년만 읽으므로 그 숫자는 재현되지 않는다.
결론(19세 이상 조건이 필요하다, HE_BMI는 /100 식이다)은 22·23년만으로도 같다.
"""
import numpy as np, pandas as pd

# 2026-12-09: 2024년 시험 데이터 운영 원칙(docs/test_set_policy.md)에 맞춰 22·23년만 읽는다.
# 원래 코드 ↓ 문서에 적힌 "3년 합계" 수치(예: HE_DM_HbA1c 1,323명 더 분류됨)는 이 줄로 낸 것이다.
# d = pd.concat([pd.read_sas(f'data/raw/hn{y}_all.sas7bdat', format='sas7bdat') for y in (22, 23, 24)], ignore_index=True)
# 최종 평가 때 2024년을 포함해 다시 돌리려면 위 줄을 살리고 아래 줄을 주석 처리한다.
YEARS = (22, 23)
d = pd.concat([pd.read_sas(f'data/raw/hn{y}_all.sas7bdat', format='sas7bdat') for y in YEARS], ignore_index=True)
d.columns = [c.lower() for c in d.columns]
NA = np.nan
def where(cond, val):  # SAS: IF cond THEN x = val; 아니면 결측
    return pd.Series(np.where(cond, val, NA), index=d.index).where(cond)

out = {}
# sm_presnt
c = (d.bs1_1.isin([1, 2]) & d.bs3_1.isin([1, 2, 3])) | (d.bs1_1 == 3)
out['sm_presnt'] = where(c, ((d.bs1_1 == 2) & d.bs3_1.isin([1, 2])).astype(float))
# dr_month
c = d.bd1.isin([1, 2]) & d.bd1_11.isin([1, 2, 3, 4, 5, 6, 8])
out['dr_month'] = where(c, ((d.bd1 == 2) & d.bd1_11.isin([3, 4, 5, 6])).astype(float))
# pa_aerobic (표 19)
def block(a, n, h, m):
    ok = (d[a] == 1) & d[n].isin(range(1, 8)) & ~d[h].isin([88, 99]) & d[h].notna() & ~d[m].isin([88, 99]) & d[m].notna()
    hb = (d[h] * 60 + d[m]).where(ok)
    t = (d[n] * hb).where(ok)                       # BE3_x1=2 는 do-블록 밖이라 결측으로 남음 (SAS 그대로)
    valid = ((d[a] == 1) & d[n].isin(range(1, 8)) & hb.notna()) | (d[a] == 2)
    return t, valid
vig1, v1 = block('be3_71', 'be3_72', 'be3_73', 'be3_74')
mod1, v2 = block('be3_81', 'be3_82', 'be3_83', 'be3_84')
vig2, v3 = block('be3_75', 'be3_76', 'be3_77', 'be3_78')
mod2, v4 = block('be3_85', 'be3_86', 'be3_87', 'be3_88')
walk2, v5 = block('be3_91', 'be3_92', 'be3_93', 'be3_94')
ssum = lambda *s: pd.concat(s, axis=1).sum(axis=1, min_count=1)   # SAS sum(): 모두 결측이면 결측
vig_t = ssum(vig1, vig2); sum_mw = ssum(mod1, walk2, mod2)
hour_vm = ssum(vig_t * 2, sum_mw)
out['pa_aerobic'] = where(v1 & v2 & v3 & v4 & v5, ((sum_mw >= 150) | (vig_t >= 75) | (hour_vm >= 150)).astype(float))
# HE_BMI, HE_obe
# 공개 HE_BMI는 키를 /100 으로 나눈 식과 비트 단위로 같고 임신부도 계산됨 (지침서 SAS의 *0.01·임신부 제외와 다름)
out['HE_BMI'] = d.he_wt / (d.he_ht / 100) ** 2
bmi = out['HE_BMI'].where(d.he_dprg.isna())   # HE_obe만 임신부 제외
out['HE_obe'] = pd.cut(bmi, [0, 18.5, 23, 25, 30, 35, np.inf], right=False, labels=False).astype(float) + 1
out['HE_obe'] = out['HE_obe'].where(bmi > 0)
# HE_HCHOL, HE_HTG
c = d.he_chol.notna() & (d.he_fst >= 8) & d.di2_2.isin([1, 2, 3, 4, 5, 8])
out['HE_HCHOL'] = where(c, ((d.he_chol >= 240) | d.di2_2.isin([1, 2, 3, 4])).astype(float))
c = d.he_tg.notna() & (d.he_fst >= 12)
out['HE_HTG'] = where(c, (d.he_tg >= 200).astype(float))

# HE_DM_HbA1c (본문 44(52))
c = d.he_dprg.isna() & d.he_glu.notna() & (d.he_fst >= 8) & d.de1_dg.isin([0, 1, 8]) & d.de1_31.isin([0, 1, 8]) & d.de1_32.isin([0, 1, 8]) & d.he_hba1c.notna()
g, h = d.he_glu, d.he_hba1c
dm = pd.Series(np.where((g >= 126) | (d.de1_31 == 1) | (d.de1_32 == 1) | (d.de1_dg == 1) | (h >= 6.5), 3,
              np.where(((g >= 100) & (g < 126)) | ((h >= 5.7) & (h <= 6.4)), 2, 1)), index=d.index)
out['HE_DM_HbA1c'] = dm.astype(float).where(c)
# HE_HP (본문 44(52)) — 전단계는 "또는". 변수설명서 177(185)의 "이고"가 아님
s_, d_, m_ = d.he_sbp, d.he_dbp, d.di1_2
c = s_.notna() & d_.notna() & m_.isin([1, 2, 3, 4, 5, 8])
hp = np.select([(s_ >= 140) | (d_ >= 90) | m_.isin([1, 2, 3, 4]),
                ((s_ >= 130) & (s_ < 140)) | ((d_ >= 80) & (d_ < 90)),
                (s_ >= 120) & (s_ < 130) & (d_ > 0) & (d_ < 80),
                (s_ > 0) & (s_ < 120) & (d_ > 0) & (d_ < 80)], [4, 3, 2, 1], np.nan)
out['HE_HP'] = pd.Series(hp, index=d.index).where(c)

ADULT_ONLY = {'HE_DM_HbA1c', 'HE_HP', 'HE_HCHOL', 'HE_HTG', 'HE_obe'}   # 지침서 SAS에는 없고 공개 열에는 적용된 19세 이상 조건
fails = 0
for name, mine in out.items():
    pub = d[name.lower()]
    m = mine.where(d.age >= 19) if name in ADULT_ONLY else mine
    if name == 'HE_BMI':
        n = int(((m != pub) & ~(m.isna() & pub.isna())).sum())   # 비트 단위 일치
    else:
        n = int((m.fillna(-1) != pub.fillna(-1)).sum())
    print(f'{name:11s} 불일치 {n}')
    fails += n
assert fails == 0, '공개 파생변수 재현 실패'

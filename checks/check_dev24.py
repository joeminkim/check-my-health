"""검산: 2024년 학습 절반을 더한 자료(prep/data_dev24.py)가 test 절반을 막고, 2022–23년과 같은 코드로 들어오는지.
실행: python_modeling 폴더에서 python3 checks/check_dev24.py   (python3 -O 로도 같아야 한다)

2026-12-15 기준 예상 출력: 검산 7개 모두 통과, 11,648명 (2024년 2,392명·양성 342명)
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prep"))
import data as D
import data_dev24 as V
import features as F

checks = []


def ok(name, passed, detail=""):
    checks.append((name, bool(passed), detail))


# 목록이 바뀌면 멈추나 — 기대 해시를 바꿔서 읽어 본다
saved = V.SPLIT_SHA256
V.SPLIT_SHA256 = "0" * 64
try:
    V.train_psus()
    ok("분할 목록 해시가 다르면 멈춘다", False, "통과시켰다")
except RuntimeError:
    ok("분할 목록 해시가 다르면 멈춘다", True)
V.SPLIT_SHA256 = saved

train, test = V.train_psus()
c, y = V.load_cohort()            # 연도별 대상·양성 기대값은 이 안에서 확인한다
c24 = c[c.year == 2024]

ok("test 조사구가 한 명도 없다", not (set(c24.psu) & test), sorted(set(c24.psu) & test)[:5])
ok("2024년 조사구가 모두 학습 쪽이다", set(c24.psu) <= train, sorted(set(c24.psu) - train)[:5])
ok("연도가 2022·2023·2024년이다", set(c.year) == {2022, 2023, 2024}, sorted(set(c.year)))
ok("인원이 11,648명·양성 1,584명이다", (len(c), int(y.sum())) == (11648, 1584), (len(c), int(y.sum())))

# 응답 코드: 보기를 고르는 문항에서 2024년에만 나오는 코드가 있나
# 숫자를 직접 적는 문항(나이·키·잔 수·시간·분 등)은 뺀다 — 2024년에 처음 나온
# 숫자(예: 35잔, 50분)는 새 코드가 아니다. 그 문항의 특수 코드(88·99·888·999)는
# 지침서 원문에 적혀 있고 prep/features.py 가 다룬다.
NUMERIC = {"age", "he_ht", "he_wt", "he_wc", "bs3_2", "bd2_14", "be8_1", "be8_2",
           *(f"be3_{a}{b}" for a in (7, 8, 9) for b in range(1, 9) if f"be3_{a}{b}" in F.ALLOW
             and F.ALLOW[f"be3_{a}{b}"][0].endswith(("시간", "분")))}
old = c[c.year != 2024]
new_codes = {}
for v in sorted(set(F.ALLOW) - NUMERIC):
    seen = set(old[v].dropna().unique())
    if len(seen) <= 20:
        extra = set(c24[v].dropna().unique()) - seen
        if extra:
            new_codes[v] = sorted(extra)
ok("2024년에만 나오는 응답 코드가 없다", not new_codes, new_codes)

# 입력 만들기: 2024년에도 사람 수가 그대로고, 범주형 값이 2022–23년 안에 있나
X = F.build(c[list(F.ALLOW)])
cat = [v for v in F.MODEL_INPUTS if X[v].dropna().nunique() <= 10]
wrong = {v: sorted(set(X.loc[c.year == 2024, v].dropna()) - set(X.loc[c.year != 2024, v].dropna()))
         for v in cat}
wrong = {k: w for k, w in wrong.items() if w}
ok(f"입력을 만들어도 사람 수가 그대로이고 범주형 {len(cat)}개 값이 2022–23년 안에 있다",
   len(X) == len(c) and not wrong, wrong or f"{len(X)} vs {len(c)}")

print(f"{len(c):,}명 (2024년 학습 절반 {len(c24):,}명·양성 {int(y[c.year == 2024].sum()):,}명)\n")
for name, passed, detail in checks:
    print(f"  {'✅' if passed else '❌'}  {name}" + (f"   → {detail}" if not passed else ""))
failed = [n for n, p, _ in checks if not p]
print(f"\n{len(checks) - len(failed)}/{len(checks)} 통과")
sys.exit(1 if failed else 0)

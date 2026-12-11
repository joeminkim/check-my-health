"""검산: 모델 입력에 피검사·검진 측정값이 섞이지 않았는지.
실행: python_modeling 폴더에서 python checks/check_no_leakage.py

왜 따로 두는가
    이 검산은 eda/03_features.ipynb 에도 있다. 그런데 노트북은 "보려고" 돌리는
    것이고, 모델을 만들며 입력을 바꿀 때마다 17셀을 다시 돌릴 사람은 없다.
    누설은 **실패가 조용하다** — 혈당이 입력에 섞이면 에러가 나지 않고 성능이
    좋아진다. 좋아진 것을 의심할 사람은 없다. 그래서 한 줄로 돌아가야 한다.

읽는 범위: 2022·2023년만 (docs/test_set_policy.md).

2026-12-11 기준 예상 출력: 검산 9개 모두 통과, 모델 입력 18개 / 허용 43개
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prep"))
import features as F

# 정답을 만드는 데 쓴 열. 입력에 하나라도 있으면 모델은 정답을 베껴 쓴다.
ANSWER = ["he_glu", "he_hba1c", "he_dm_hba1c", "he_fst",
          "de1_dg", "de1_31", "de1_32"]

# 열 이름에 이것이 들어 있으면 피검사·검진 측정값일 가능성이 높다.
# 접두사로 출처를 알 수 없다는 것은 D-036 에 적었다 — 그래서 이것은 보조 장치이고,
# 1차 방어는 허용 목록이다. 설문인데 이름이 걸리는 것은 아래 EXEMPT 에 적는다.
SUSPECT = ["glu", "hba1c", "chol", "_tg", "sbp", "dbp", "_bp",
           "crea", "_bun", "_ast", "_alt", "_hb", "_wbc", "insulin"]
EXEMPT = {"he_hpfh1", "he_hpfh2", "he_hpfh3",   # 고혈압 가족력 — 설문이다
          "he_hlfh1", "he_hlfh2", "he_hlfh3"}   # 고지혈증 가족력 — 설문이다

RAW   = str(ROOT / "data/raw/hn{y}_all.sas7bdat")
CACHE = ROOT / "data/interim/hn2223.parquet"
YEARS = (22, 23)


def load():
    import os
    src = max(os.path.getmtime(RAW.format(y=y)) for y in YEARS)
    if CACHE.exists() and CACHE.stat().st_mtime > src:
        return pd.read_parquet(CACHE)
    frames = []
    for y in YEARS:
        t = pd.read_sas(RAW.format(y=y), encoding="cp949")
        t.columns = [c.lower() for c in t.columns]
        t["year"] = 2000 + y
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def main():
    d = load()
    d.columns = [c.lower() for c in d.columns]

    OK, DX = [0, 1, 8], ["de1_dg", "de1_31", "de1_32"]
    cohort = ((d.age >= 19) & d.he_dprg.isna() & d[DX].isin(OK).all(axis=1)
              & ~((d.de1_dg == 1) | (d.de1_31 == 1) | (d.de1_32 == 1))
              & d.he_fst.notna() & (d.he_fst >= 8) & d.he_hba1c.notna())
    X = F.build(d[cohort])

    checks = []

    def ok(name, passed, detail=""):
        checks.append((name, bool(passed), detail))

    # --- 1차 방어: 허용 목록 ---
    ok("허용 목록과 금지 목록이 겹치지 않는다",
       not (set(F.ALLOW) & set(F.DENY)),
       sorted(set(F.ALLOW) & set(F.DENY)))
    ok("허용 목록과 보류 목록이 겹치지 않는다",
       not (set(F.ALLOW) & set(F.HOLD)),
       sorted(set(F.ALLOW) & set(F.HOLD)))
    ok("허용 목록의 모든 열이 자료에 있다",
       not (set(F.ALLOW) - set(d.columns)),
       sorted(set(F.ALLOW) - set(d.columns)))

    # --- 2차 방어: 만들어진 입력 ---
    ok("모델 입력에 금지된 열이 없다",
       not (set(X.columns) & set(F.DENY)),
       sorted(set(X.columns) & set(F.DENY)))
    ok("모델 입력에 정답의 재료가 없다",
       not (set(X.columns) & set(ANSWER)),
       sorted(set(X.columns) & set(ANSWER)))
    ok("모델 입력 이름이 명단과 정확히 같다",
       list(X.columns) == F.MODEL_INPUTS,
       f"{list(X.columns)} vs {F.MODEL_INPUTS}")

    # --- 3차 방어: 이름으로 의심되는 것 ---
    suspect = sorted(v for v in F.ALLOW
                     if v not in EXEMPT and any(s in v for s in SUSPECT))
    ok("허용 목록에 피검사처럼 보이는 이름이 없다", not suspect, suspect)

    # --- 사람 수가 변하지 않았는지 ---
    ok("입력을 만들어도 사람 수가 그대로다", len(X) == int(cohort.sum()),
       f"{len(X)} vs {int(cohort.sum())}")
    ok("분석 대상이 9,256명이다", len(X) == 9256, len(X))

    print(f"모델 입력 {X.shape[1]}개 · 허용 {len(F.ALLOW)}개 · 보류 {len(F.HOLD)}개 "
          f"· 금지 {len(F.DENY)}개 · {len(X):,}명\n")
    for name, passed, detail in checks:
        print(f"  {'✅' if passed else '❌'}  {name}" + (f"   → {detail}" if not passed else ""))

    failed = [n for n, p, _ in checks if not p]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} 통과")
    if failed:
        print("\n실패한 검산이 있다. 입력을 고치기 전에 이것을 먼저 해결해야 한다.")
        sys.exit(1)


if __name__ == "__main__":
    main()

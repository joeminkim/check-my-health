"""검산: 모델 입력에 피검사·검진 측정값이 섞이지 않았는지.
실행: python_modeling 폴더에서 python checks/check_no_leakage.py

왜 따로 두는가
    이 검산은 eda/03_features.ipynb 에도 있다. 그런데 노트북은 "보려고" 돌리는
    것이고, 모델을 만들며 입력을 바꿀 때마다 17셀을 다시 돌릴 사람은 없다.
    누설은 **실패가 조용하다** — 혈당이 입력에 섞이면 에러가 나지 않고 성능이
    좋아진다. 좋아진 것을 의심할 사람은 없다. 그래서 한 줄로 돌아가야 한다.

읽는 범위: 2022·2023년만 (docs/test_set_policy.md).

예상 출력: 검산 15개 모두 통과, 입력 후보 18개 / 허용 열 43개 (2026-12-31)

읽기와 대상·정답은 prep/data.py 가 맡는다. 그 안에서 연도가 {2022, 2023} 인지,
공표 판정 결과와 사람 단위로 같은지, 연도별 대상·양성 수가 맞는지 확인한다.
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prep"))
import data as D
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

def main():
    # prep/data.py 가 읽으면서 연도와 연도별 대상·양성 수를 확인한다.
    # 대상자 수만 보면 정답 기준이 바뀐 것을 놓친다 — 110 을 111 로 바꾸면
    # 대상자는 그대로이고 양성만 줄어든다.
    c, y = D.load_cohort()

    # 허용 목록에 적힌 열만 넘긴다. 전체를 넘기면 변환 코드가 허용 목록 밖
    # 열을 읽어도 막을 장치가 없다.
    X = F.build(c[list(F.ALLOW)])

    checks = []

    def ok(name, passed, detail=""):
        checks.append((name, bool(passed), detail))

    # ── 2024년을 막는 장치가 `python -O` 에서도 살아 있나 ────────────────
    #
    # 이것이 왜 검산에 있어야 하나. 전에는 `assert` 로 막았는데, `-O` 는 assert
    # 를 통째로 지운다. 그래서 **이 프로젝트에서 제일 센 규칙이 플래그 하나로
    # 사라졌다.** 그리고 -O 는 실제로 쓴다 — 모델 로드 검산을 -O 로도 돌린다.
    #
    # 세는 법: 별도 프로세스에서 YEARS 에 24 를 넣은 사본을 import 해보고,
    # 두 실행 모두 막는지 본다. 코드를 읽어서 "assert 가 없다" 를 확인하는
    # 것으로는 부족하다 — 나중에 다른 곳에 assert 로 다시 들어올 수 있다.
    import subprocess, tempfile, shutil, pathlib
    with tempfile.TemporaryDirectory() as 임시:
        사본 = pathlib.Path(임시) / "prep"
        shutil.copytree(ROOT / "prep", 사본)
        d = 사본 / "data.py"
        원 = d.read_text()
        assert "YEARS = (22, 23)" in 원, "YEARS 줄을 못 찾았다 — 이 검산이 헛돈다"
        d.write_text(원.replace("YEARS = (22, 23)", "YEARS = (22, 23, 24)"))
        for 깃발, 이름 in ([], "일반 실행"), (["-O"], "python -O"):
            r = subprocess.run([sys.executable, *깃발, "-c", "import data"],
                               cwd=사본, capture_output=True, text=True)
            ok(f"YEARS 에 2024 를 넣으면 막는다 ({이름})", r.returncode != 0,
               "통과시켰다" if r.returncode == 0 else r.stderr.strip().splitlines()[-1][:60])
        남은assert = [f"{f.name}:{i}" for f in 사본.glob("*.py")
                     for i, l in enumerate(f.read_text().splitlines(), 1)
                     if l.strip().startswith("assert") and ("YEAR" in l or "연도" in l)]
        ok("연도 검사에 assert 가 남아 있지 않다", not 남은assert, str(남은assert))

    # --- 1차 방어: 허용 목록 ---
    ok("허용 목록과 금지 목록이 겹치지 않는다",
       not (set(F.ALLOW) & set(F.DENY)),
       sorted(set(F.ALLOW) & set(F.DENY)))
    ok("허용 목록과 보류 목록이 겹치지 않는다",
       not (set(F.ALLOW) & set(F.HOLD)),
       sorted(set(F.ALLOW) & set(F.HOLD)))
    ok("허용 목록의 모든 열이 자료에 있다",
       not (set(F.ALLOW) - set(c.columns)),
       sorted(set(F.ALLOW) - set(c.columns)))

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

    # --- 사람 수와 정답 ---
    ok("입력을 만들어도 사람 수가 그대로다", len(X) == len(c), f"{len(X)} vs {len(c)}")
    ok("분석 대상이 9,256명이다", len(X) == 9256, len(X))
    ok("양성이 1,242명이다", int(y.sum()) == 1242, int(y.sum()))
    ok("연도가 2022·2023년뿐이다", set(c.year.unique()) == {2022, 2023},
       sorted(c.year.unique()))

    # --- 범주형 입력의 값 목록 ---
    # 최솟값·최댓값만 보면 성별에 99 가 들어가도 "최대 99" 로만 보이고,
    # 가족력의 모름 845명을 전부 "없음" 으로 채워도 0 과 1 그대로다.
    CATEGORIES = {"sex": ({1, 2}, 0), "smoking": ({0, 1, 2}, 99),
                  "ecigarette": ({0, 1}, 99), "dm_family": ({0, 1}, 845),
                  "htn_dx": ({0, 1}, 0), "htn_med": ({0, 1}, 0),
                  "dyslip_dx": ({0, 1}, 0), "dyslip_med": ({0, 1}, 0),
                  "binge": ({1, 2, 3, 4, 5}, 95)}
    wrong = []
    for v, (allowed, n_na) in CATEGORIES.items():
        seen, got = set(X[v].dropna().unique()), int(X[v].isna().sum())
        if seen - allowed:
            wrong.append(f"{v} 값 {sorted(seen - allowed)}")
        if got != n_na:
            wrong.append(f"{v} 모름 {got:,}≠{n_na:,}")
    ok(f"범주형 {len(CATEGORIES)}개의 값 목록과 모름 수가 맞다", not wrong, wrong)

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

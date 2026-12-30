"""앱의 적용 대상 게이트가 학습 대상자 정의와 일치하는지 확인한다.

`prep/data.py` 의 `cohort_mask()` 는 일곱 조건으로 학습 대상을 가린다. 그 조건은
**성격이 둘로 갈린다.**

    사람에 관한 조건 — 앱이 막아야 한다
        age >= 19 · he_dprg.isna() · de1_* 로 진단받지 않음·알 수 있음
    자료를 얻을 수 있었나에 관한 조건 — 앱이 막아서는 안 된다
        he_fst.notna() · he_fst >= 8 · he_hba1c.notna()

뒤의 셋을 막으면 앱이 아무에게도 쓸 수 없다. **앱 사용자는 정의상 그 검사를 받지
않은 사람**이고, 받았다면 이 앱이 필요 없다. 그래서 이 검산은 양방향으로 본다 —
앞의 셋으로 빠진 사람은 막히고, 뒤의 셋으로만 빠진 사람은 통과해야 한다.

    python3 checks/check_eligibility.py
"""
import sys, warnings, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prep"))
warnings.filterwarnings("ignore")

sys.path.insert(0, str(ROOT / "checks"))
import data as D, app_input as A
from _reverse import gate_answers                # 역변환은 한 곳에만 둔다

ok = bad = 0
def chk(label, cond, note=""):
    global ok, bad
    ok, bad = (ok + 1, bad) if cond else (ok, bad + 1)
    print(f"  {'✅' if cond else '❌'} {label} {note}")


def verdict(r):
    """통과 / 적용대상아님 / 입력오류 중 하나."""
    try:
        A.check_eligible(gate_answers(r))
        return "통과"
    except A.NotEligibleError:
        return "적용대상아님"
    except A.InputError:
        return "입력오류"


d = D.load()
m = D.cohort_mask(d)
print(f"[원자료 {len(d):,}명 · 학습 대상 {int(m.sum()):,}명]")

# ── 1. 대상자는 전원 통과해야 한다 ──────────────────────────────────────
inside = d[m]
v = inside.apply(verdict, axis=1).value_counts().to_dict()
chk(f"대상자 {len(inside):,}명 전원 통과", v.get("통과", 0) == len(inside),
    f"({v})")

# ── 2. 사람 조건으로 빠진 사람은 막혀야 한다 ────────────────────────────
adult   = d.age >= 19
not_prg = d.he_dprg.isna()
dx_ok   = d[D.DX].isin(D.OK_DX).all(axis=1)
no_dm   = ~((d.de1_dg == 1) | (d.de1_31 == 1) | (d.de1_32 == 1))

print("\n[사람 조건으로 빠진 사람 — 막혀야 한다]")
# 나이 0 은 _positive 가 입력오류로 잡는다. 앱에서 0 은 오타이지 사람이 아니다.
CASES = [
    ("19세 미만 (1~18세)", (d.age >= 1) & (d.age < 19)),
    ("임신 중",            adult & ~not_prg),
    ("당뇨 진단받음",       adult & not_prg & ~no_dm),
    ("진단 여부 불명",      adult & not_prg & no_dm & ~dx_ok),
]
for why, mask in CASES:
    sub = d[mask]
    if not len(sub):
        chk(f"{why} — 해당자 없음", True, "(검증 못 함)"); continue
    r = sub.apply(verdict, axis=1).value_counts().to_dict()
    chk(f"{why} {len(sub):,}명 전원 막힌다",
        r.get("적용대상아님", 0) == len(sub), f"({r})")

# ── 3. 자료 가용 조건으로만 빠진 사람은 통과해야 한다 ───────────────────
# 이게 이 검산의 핵심이다. 여기서 막히면 앱이 아무에게도 쓸 수 없다.
blood_only = adult & not_prg & dx_ok & no_dm & ~m
print(f"\n[채혈·공복·당화혈색소 때문에만 빠진 사람 — 통과해야 한다]")
sub = d[blood_only]
r = sub.apply(verdict, axis=1).value_counts().to_dict()
chk(f"{len(sub):,}명 전원 통과", r.get("통과", 0) == len(sub), f"({r})")

# ── 4. 게이트가 막는 조건이 cohort_mask 의 셋과 정확히 같은지 ───────────
# 사람 조건을 다 만족하는 사람 = 게이트를 통과하는 사람 이어야 한다 (나이 1 이상에서)
human_ok = adult & not_prg & dx_ok & no_dm
testable = d[d.age >= 1]
passed = testable.apply(verdict, axis=1) == "통과"
chk("게이트 통과 = 사람 조건 셋을 모두 만족",
    bool((passed.values == human_ok[testable.index].values).all()),
    f"(통과 {int(passed.sum()):,}명 · 사람 조건 만족 {int(human_ok[testable.index].sum()):,}명)")

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

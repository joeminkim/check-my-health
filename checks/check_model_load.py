"""저장된 모델의 로드 검산이 실제로 막는지 확인한다.

python3 checks/check_model_load.py
python3 -O checks/check_model_load.py     ← -O 에서도 같은 결과여야 한다
"""
import json, shutil, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "prep"))
import numpy as np
import model as M

ok = bad = 0


def chk(label, cond, note=""):
    global ok, bad
    if cond: ok += 1
    else:    bad += 1
    print(f"  {'✅' if cond else '❌'} {label} {note}")


def with_meta(fix):
    """메타데이터를 고친 사본을 만들어 load() 를 불러 본다. 돌려주는 값은 예외 또는 None."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        shutil.copy(M.STORE / f"{M.NAME}.joblib", d / "t.joblib")
        meta = json.loads((M.STORE / f"{M.NAME}.json").read_text())
        fix(meta)
        (d / "t.json").write_text(json.dumps(meta, ensure_ascii=False))
        keep, M.STORE = M.STORE, d
        try:
            M.load("t")
            return None
        except Exception as e:
            return e
        finally:
            M.STORE = keep


print(f"[{'-O (assert 제거됨)' if not __debug__ else '보통 실행'}]")
pipe, meta = M.load()
chk("정상 파일은 열린다", True)
got = M.predict(pipe, __import__("pandas").DataFrame(meta["검산용 입력"]), meta["입력"])
off = float(np.abs(got - np.array(meta["검산용 기대 확률"])).max())
chk("합성 입력 6줄이 기대 확률과 같다", off < 1e-9, f"최대 차이 {off:.3g}")

print("\n[검산이 실제로 막나 — 전부 막아야 한다]")
chk("확률을 1e-6 틀리게 하면 막는다",
    with_meta(lambda m: m["검산용 기대 확률"].__setitem__(0, m["검산용 기대 확률"][0] + 1e-6)) is not None)
chk("기대 확률 키를 지우면 막는다",
    with_meta(lambda m: m.pop("검산용 기대 확률")) is not None)
chk("줄 수를 1개로 줄이면 막는다",
    with_meta(lambda m: (m.__setitem__("검산용 입력", m["검산용 입력"][:1]),
                         m.__setitem__("검산용 기대 확률", m["검산용 기대 확률"][:1]))) is not None)

# **NaN 함정.** abs(got-want).max() 가 NaN 이면 `NaN >= tol` 은 False 라서
# 통과한다. "틀리면 멈춘다" 가 "모르면 통과한다" 로 뒤집힌다 — D-057.
for 이름, 값 in [("NaN", float("nan")), ("inf", float("inf")), ("-inf", float("-inf"))]:
    e = with_meta(lambda m, v=값: m["검산용 기대 확률"].__setitem__(0, v))
    chk(f"기대 확률에 {이름} 을 넣으면 막는다", e is not None,
        f"({type(e).__name__}: {str(e)[:50]})" if e else "❌ 통과시킨다")

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

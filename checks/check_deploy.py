"""배포 번들만으로 API 가 도는지 확인한다. **빌드 때 돌려서 실패하면 배포를 막는다.**

계획의 세 겹 중 가운데다 — 버전 고정(`api/requirements.txt`) · **빌드 때 검산(이 파일)** ·
서버 시작 때 검산(`api/main.py` 의 `_warm`).

왜 따로 필요한가. `check_api.py` 는 **sklearn 이 깔린 개발 환경**에서 돈다. 그래서
"안 올라왔다" 만 확인하고, 배포 환경처럼 **없을 때도 도는지**는 확인하지 못한다.
여기서는 `sklearn`·`scipy`·`joblib`·`prep/data.py` 를 **import 자체가 실패하도록
막아** 놓고 전체 경로를 돌린다. 하나라도 실제로 필요하면 여기서 터진다.

    python3 checks/check_deploy.py
"""
import sys, warnings, pathlib, importlib.abc, importlib.machinery

ROOT = pathlib.Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore")

ok = bad = 0
def chk(label, cond, note=""):
    global ok, bad
    ok, bad = (ok + 1, bad) if cond else (ok, bad + 1)
    print(f"  {'✅' if cond else '❌'} {label} {note}")


# ── 배포에 없는 것을 막는다. import 보다 먼저 걸어야 한다 ────────────────
막을것 = {"sklearn", "scipy", "joblib", "data"}

class 차단(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in 막을것:
            raise ImportError(f"배포 환경에 없는 모듈이다: {name} "
                              f"(api/requirements.txt 에 없다)")
        return None

sys.meta_path.insert(0, 차단())
for m in list(sys.modules):
    if m.split(".")[0] in 막을것:
        del sys.modules[m]

print("[배포 번들만으로 돈다]")
# **차단이 실제로 걸렸는지 먼저 본다.** 안 걸렸으면 아래 전부가 개발 환경에서
# 그냥 돌아간 것이고, 이 파일은 실패할 수 없는 검산이 된다 — D-049 §6.
막힌것 = []
for m in sorted(막을것):
    try:
        __import__(m)
    except ImportError:
        막힌것.append(m)
chk("차단이 실제로 걸렸다", 막힌것 == sorted(막을것),
    f"(막힌 것 {막힌것} / 막아야 할 것 {sorted(막을것)})")
if 막힌것 != sorted(막을것):
    raise SystemExit("차단이 안 걸렸다 — 아래 검사는 아무것도 증명하지 못한다")

sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "prep"))
try:
    import api.index as api
    chk("api.index 이 import 된다", True)
except ImportError as e:
    chk("api.index 이 import 된다", False, f"({e})"); raise SystemExit(1)

from fastapi.testclient import TestClient

정상 = dict(age=52, sex="남", height_cm=172.0, weight_kg=78.0, dm_dx="없다",
            dm_family="없다", smoked_ever="있다", smoking_now="매일",
            htn_dx="있다", htn_med="복용", dyslip_dx="없다", dyslip_med=None,
            drink_freq="주2-3회", binge_freq="월1회")

with TestClient(api.app, raise_server_exceptions=False) as c:
    h = c.get("/api/healthz")
    chk("/api/healthz 200 · ready", h.status_code == 200 and h.json().get("ready") is True,
        f"({h.status_code})")
    chk("시작 검산이 돌았다", isinstance(h.json().get("준비까지"), (int, float)),
        f"({h.json().get('준비까지')}ms)")

    r = c.post("/api/predict", json=정상)
    chk("합성 입력이 200 · 확률이 0~1", r.status_code == 200 and 0 < r.json()["probability"] < 1,
        f"({r.json().get('probability')})")

    r = c.post("/api/predict", json={**정상, "dm_dx": "있다"})
    chk("적용 대상 아님 → 422 · 확률 칸 없음",
        r.status_code == 422 and "probability" not in r.json(), f"({r.status_code})")

    r = c.post("/api/predict", json={**정상, "drink_freq": "매일"})
    chk("입력 오류 → 400", r.status_code == 400, f"({r.status_code})")

# ── 요구 파일이 막은 것을 담고 있지 않은지 ──────────────────────────────
req = (ROOT / "requirements.txt").read_text().lower()
줄 = [l.split("#")[0].strip() for l in req.splitlines()]
줄 = [l for l in 줄 if l]
새어든것 = [l for l in 줄 if any(m in l for m in ("scikit", "sklearn", "scipy", "joblib"))]
chk("requirements.txt 에 sklearn·scipy 가 없다", not 새어든것,
    f"({새어든것})" if 새어든것 else f"({줄})")

# **버전이 고정돼 있나.** 고정하지 않으면 배포마다 다른 조합이 깔린다 — D-053
안고정 = [l for l in 줄 if "==" not in l]
chk("배포 의존성 버전이 모두 고정돼 있다", not 안고정,
    f"(고정 안 된 것 {안고정})" if 안고정 else f"({len(줄)}개)")

onnx = ROOT / "models" / "dm_risk_v1.onnx"
chk("배포에 가는 모델 파일이 있다", onnx.exists(),
    f"({onnx.stat().st_size:,} bytes)" if onnx.exists() else "없다")

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

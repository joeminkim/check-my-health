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

정상 = dict(age=52, sex="남", height_cm=172.0, weight_kg=78.0, dm_dx="없다",
            dm_family="없다", smoked_ever="있다", smoking_now="매일",
            htn_dx="있다", htn_med="복용", dyslip_dx="없다", dyslip_med=None,
            drink_freq="주2-3회", binge_freq="월1회")

# ── HTTP 를 거치지 않는다. **배포 의존성에 httpx 가 없다** ───────────────
# `fastapi.testclient` 는 httpx 를 요구한다. 그것까지 배포에 넣으면 테스트
# 도구가 운영에 올라간다. 실제로 3.12 + 고정 버전만 깐 환경에서 돌려 보니
# `RuntimeError: starlette.testclient 모듈은 httpx 가 필요하다` 로 터졌다.
# 그래서 빌드 때 검산은 같은 함수를 **직접** 부른다. 상태 코드(400·422·503)는
# 개발 환경의 check_api.py 가 본다 — D-060.
import app_input as A
import model as M

api._warm()
chk("시작 검산을 통과했다 (ready)", api.STATE["ready"] is True,
    f"({api.STATE['load_ms']}ms)" if api.STATE["ready"] else f"({api.STATE['why']})")

cols = M.load_meta()["입력"]
확률 = float(M.onnx_predict(api.ONNX, A.to_model(정상), cols)[0])
chk("합성 입력의 확률이 0~1", 0 < 확률 < 1, f"({확률:.6f})")

for why, 답, 기대 in [("적용 대상 아님", {**정상, "dm_dx": "있다"}, A.적용대상아님),
                      ("입력 오류",      {**정상, "drink_freq": "매일"}, A.입력오류)]:
    try:
        A.to_model(답)
        chk(f"{why} 를 막는다", False, "통과시켰다")
    except 기대:
        chk(f"{why} 를 막는다", True, f"({기대.__name__})")

# httpx 가 있는 개발 환경에서는 상태 코드까지 본다. 배포 빌드에서는 건너뛴다.
try:
    from fastapi.testclient import TestClient
except Exception:
    print("  ·  httpx 가 없어 HTTP 검사는 건너뛴다 (배포 환경에서는 정상이다)")
else:
    with TestClient(api.app, raise_server_exceptions=False) as c:
        h = c.get("/api/healthz")
        chk("/api/healthz 200 · ready", h.status_code == 200 and h.json().get("ready") is True,
            f"({h.status_code})")
        r = c.post("/api/predict", json=정상)
        chk("HTTP 로도 같은 확률",
            r.status_code == 200 and abs(r.json()["probability"] - round(확률, 6)) < 1e-9,
            f"({r.json().get('probability')})")
        r = c.post("/api/predict", json={**정상, "dm_dx": "있다"})
        chk("적용 대상 아님 → 422 · 확률 칸 없음",
            r.status_code == 422 and "probability" not in r.json(), f"({r.status_code})")
        r = c.post("/api/predict", json={**정상, "drink_freq": "매일"})
        chk("입력 오류 → 400", r.status_code == 400, f"({r.status_code})")

# ── 배포 설정 ───────────────────────────────────────────────────────────
print("\n[배포 설정]")
import tomllib
cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
deps = cfg["project"]["dependencies"]

새어든것 = [d for d in deps if any(m in d.lower() for m in ("scikit", "sklearn", "scipy", "joblib"))]
chk("의존성에 sklearn·scipy 가 없다", not 새어든것, f"({새어든것})" if 새어든것 else f"({deps})")

# **버전이 고정돼 있나.** 고정하지 않으면 배포마다 다른 조합이 깔린다 — D-053
안고정 = [d for d in deps if "==" not in d]
chk("의존성 버전이 모두 고정돼 있다", not 안고정,
    f"(고정 안 된 것 {안고정})" if 안고정 else f"({len(deps)}개)")

chk("requirements.txt 를 함께 두지 않았다", not (ROOT / "requirements.txt").exists(),
    "pyproject.toml 과 둘이 있으면 어느 쪽이 쓰였는지 알 수 없다")

ep = cfg.get("tool", {}).get("vercel", {}).get("entrypoint")
chk("진입점을 명시했고 그 파일이 있다", bool(ep) and (ROOT / ep).exists(), f"({ep})")

pv = (ROOT / ".python-version").read_text().strip() if (ROOT / ".python-version").exists() else None
chk("파이썬 버전을 못 박았다", pv in ("3.12", "3.13", "3.14"), f"({pv})")

onnx = ROOT / "models" / "dm_risk_v1.onnx"
chk("배포에 가는 모델 파일이 있다", onnx.exists(),
    f"({onnx.stat().st_size:,} bytes)" if onnx.exists() else "없다")

# ── 원자료가 올라갈 수 있는가 — 이게 가장 중요하다 ──────────────────────
# Vercel CLI 는 **.gitignore 를 읽지 않는다.** 기본 제외는 node_modules·.git·
# .next·.vercel·.env 뿐이고 data/ 는 거기 없다. .vercelignore 가 없으면
# 682MB 원자료가 그대로 올라간다 — D-060.
print("\n[원자료가 올라갈 수 있는가]")
vi = ROOT / ".vercelignore"
chk(".vercelignore 가 있다", vi.exists())
줄 = [l.split("#")[0].strip() for l in vi.read_text().splitlines()] if vi.exists() else []
줄 = [l for l in 줄 if l]
chk("허용 목록 방식이다 (먼저 전부 막는다)", 줄[:1] == ["/*"], f"({줄[:1]})")
허용 = [l[1:] for l in 줄 if l.startswith("!")]
chk("허용 목록에 data 가 없다", not any(a.split("/")[0] == "data" for a in 허용), f"({허용})")

def 올라가나(rel):
    """우리가 쓴 단순한 허용 목록(`/*` 다음에 `!경로`)에만 맞는 판정이다.
    Vercel 의 실제 matcher 를 재현하지 않는다 — 그래서 첫 미리보기 뒤에
    **배포된 파일 목록을 눈으로** 확인해야 한다 (D-060 미결)."""
    return any(rel == a or rel.startswith(a + "/") for a in 허용)

새는것 = [str(f.relative_to(ROOT)) for f in (ROOT / "data").rglob("*")
          if f.is_file() and 올라가나(str(f.relative_to(ROOT)))]
chk("data/ 의 어떤 파일도 올라가지 않는다", not 새는것,
    f"({len(새는것)}개 새어나간다: {새는것[:2]})" if 새는것 else
    f"(data/ 파일 {sum(1 for f in (ROOT/'data').rglob('*') if f.is_file())}개 전부 막힘)")

보내야할것 = ["api/index.py", "prep/app_input.py", "prep/model.py",
              "models/dm_risk_v1.onnx", "models/dm_risk_v1.json", "pyproject.toml"]
못가는것 = [p for p in 보내야할것 if not 올라가나(p)]
chk("보내야 할 파일은 전부 올라간다", not 못가는것, f"(빠진 것 {못가는것})" if 못가는것 else "")

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

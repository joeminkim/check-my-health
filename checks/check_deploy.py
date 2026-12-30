"""배포 번들만으로 API 가 도는지 확인한다. **빌드 때 돌린다.**

실패했을 때 Vercel 이 배포를 막는지는 확인하지 않았다 (`pyproject.toml`).

계획의 세 겹 중 가운데다 — 버전 고정(`pyproject.toml`) · **빌드 때 검산(이 파일)** ·
서버 시작 때 검산(`api/index.py` 의 `_warm`).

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

def is_blocked(name: str) -> bool:
    # `prep/data.py` 는 `data` 로도 `prep.data` 로도 import 된다. 앞 이름만 보면
    # 두 번째 길을 놓친다.
    return name.split(".")[0] in 막을것 or name.startswith("prep.data")

class ImportBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if is_blocked(name):
            raise ImportError(f"배포 환경에 없는 모듈이다: {name} "
                              f"(pyproject.toml 의존성에 없다)")
        return None

sys.meta_path.insert(0, ImportBlocker())
for m in list(sys.modules):
    if is_blocked(m):
        del sys.modules[m]

print("[배포 번들만으로 돈다]")
# **차단이 실제로 걸렸는지 먼저 본다.** 안 걸렸으면 아래 전부가 개발 환경에서
# 그냥 돌아간 것이고, 이 파일은 실패할 수 없는 검산이 된다 — D-049 §6.
#
# 경로를 **먼저** 열고 본다. 경로가 닫혀 있으면 `data`·`prep.data` 는 차단과
# 상관없이 "못 찾음" 으로 실패해서, 차단이 빠져도 이 검사가 통과했다. 그래서
# 실패 이유가 **우리 차단**인지까지 본다.
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "prep"))
막아야할것 = sorted(막을것) + ["prep.data"]
막힌것 = []
for m in 막아야할것:
    try:
        __import__(m)
    except ImportError as e:
        if "배포 환경에 없는 모듈" in str(e):
            막힌것.append(m)
chk("차단이 실제로 걸렸다", 막힌것 == 막아야할것,
    f"(막힌 것 {막힌것} / 막아야 할 것 {막아야할것})")
if 막힌것 != 막아야할것:
    raise SystemExit("차단이 안 걸렸다 — 아래 검사는 아무것도 증명하지 못한다")

try:
    import api.index as api
    chk("api.index 이 import 된다", True)
except ImportError as e:
    chk("api.index 이 import 된다", False, f"({e})"); raise SystemExit(1)

# 아래 HTTP 검사는 예측 요청을 보낸다. 저장을 가로채지 않으면 운영 열쇠가 걸린
# 셸에서 시험 줄이 Upstash 에 남는다 (없으면 data/log 에).
api.S.save_record = lambda 종류, 내용: "시험"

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

for why, 답, 기대 in [("적용 대상 아님", {**정상, "dm_dx": "있다"}, A.NotEligibleError),
                      ("입력 오류",      {**정상, "drink_freq": "매일"}, A.InputError)]:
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

        # 새 경로도 **번들 안에서** 본다. 모듈이나 모델 파일이 빠졌으면 여기서만
        # 잡힌다 — 개발 폴더에서는 빠진 파일이 그대로 있어서 통과해 버린다.
        r = c.post("/api/cards", json=정상)
        몸 = r.json() if r.status_code != 500 else {}
        chk("/api/cards 200 · 카드 셋", r.status_code == 200 and
            len(몸.get("cards", [])) == 3, f"({r.status_code})")
        chk("  셋 다 확률이 나온다",
            all(c_.get("probability") for c_ in 몸.get("cards", [])),
            str([c_.get("status") for c_ in 몸.get("cards", [])]))
        r = c.post("/api/cards", json={**정상, "dyslip_dx": "있다", "dyslip_med": "안함"})
        몸 = r.json() if r.status_code != 500 else {}
        chk("  한 카드가 막혀도 나머지는 돈다", r.status_code == 200 and
            [c_["status"] for c_ in 몸.get("cards", [])] == ["ok", "ineligible", "ok"],
            f"({r.status_code})")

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

# 진입점은 **`모듈:객체`** 형식이다. 파일 경로로 적으면 배포가 거부된다 — D-061.
ep = cfg.get("tool", {}).get("vercel", {}).get("entrypoint") or ""
mod, _, obj = ep.partition(":")
파일 = ROOT / (mod.replace(".", "/") + ".py")
chk("진입점이 모듈:객체 형식이다", bool(mod) and bool(obj) and "/" not in ep, f"({ep})")
chk("진입점 모듈 파일이 있다", 파일.exists(), f"({파일.relative_to(ROOT)})")
import importlib
chk("그 객체가 실제로 있다", hasattr(importlib.import_module(mod), obj), f"({obj})")

pv = (ROOT / ".python-version").read_text().strip() if (ROOT / ".python-version").exists() else None
chk("파이썬 버전을 못 박았다", pv in ("3.12", "3.13", "3.14"), f"({pv})")

# **등록된 모델을 전부 본다.** 하나만 보면 다른 모델이 번들에 안 들어가거나 바뀐 것을
# 못 잡는다 — 설문 API 가 셋을 모두 부른다 (docs/api_contract_cards.md 9절).
#
# `.joblib` 은 **일부러 확인하지 않는다.** 배포에 sklearn 이 없어 되읽을 수 없고,
# 그래서 번들에도 보내지 않는다. 여기서 보는 것은 ONNX 와 그 메타데이터 둘뿐이다.
import json as _json

for 이름 in ("dm_risk_v1", "lipid_risk_v1", "uric_risk_v1"):
    onnx, meta = ROOT / "models" / f"{이름}.onnx", ROOT / "models" / f"{이름}.json"
    둘다 = onnx.exists() and meta.exists()
    chk(f"{이름} 의 onnx·json 이 번들에 있다", 둘다,
        f"({onnx.stat().st_size:,} bytes)" if 둘다 else "없다")
    if not 둘다:
        continue
    m = _json.loads(meta.read_text())
    cols = m["입력"]
    got = M.onnx_predict(onnx, M.check_rows(cols), cols)
    try:
        off = M.verify_probabilities(got, m["검산용 기대 확률"], len(got), 1e-6, 이름)
        chk(f"{이름} 이 저장된 기대 확률을 재현한다", True, f"(차이 {off:.1e} · 입력 {len(cols)}칸)")
    except ValueError as e:
        chk(f"{이름} 이 저장된 기대 확률을 재현한다", False, f"({e})")

# 가상 검진표 한 장으로 로그 변환과 모델별 출력 순서까지 확인한다.
photo = api.photo_input.predict(dict(
    age=35, male=1, fasted=True, diabetes=False, pregnant=False, menstruating=False,
    glu=102, ast=28, alt=35, hb=15.2, crea=0.98, upro=0, sbp=125, dbp=82, ht=175,
    wt=78, wc=86, hba1c=None, uric=None, acr=None))
for name, expected in {"hba1c": 0.012655556201934814, "uric": 0.3078785836696625,
                       "acr": 0.009959191083908081}.items():
    chk(f"사진 모델 {name} 확률 재현", abs(photo[name]["probability"] - expected) < 1e-6)

# **"무엇이 올라가나" 는 여기서 보지 않는다.** 업로드가 빌드보다 먼저이므로
# 그때는 이미 다 올라가 있고, `.vercelignore` 자체가 배포에 없어서 읽을 수도 없다.
# 그 검사는 `checks/check_bundle.py` 가 **업로드 전에** 한다 — D-061.

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

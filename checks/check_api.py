"""API 가 올바르게 응답하는지 확인한다. 서버를 띄우지 않고 ASGI 로 직접 부른다.

보는 것 넷.
  1. **배포에 가서는 안 되는 것이 안 올라왔나** — sklearn·scipy·그리고 원자료를
     읽는 `prep/data.py`. 용량 때문이기도 하고(D-056), 원자료 경로는 배포에
     있을 이유가 없다.
  2. **검산을 통과한 뒤에만 준비 완료라고 하나** — `/healthz`.
  3. **적용 대상이 아닌 사람에게 확률을 주지 않나** — 422 응답에 확률 칸이
     아예 없어야 한다. 0 이나 null 로 들어 있으면 화면이 그것을 그릴 수 있다.
  4. **입력오류와 적용대상아님을 다른 상태 코드로 가르나** — 400 / 422.
     같은 코드로 주면 화면이 두 경우에 같은 안내를 보여주게 된다 (D-055).

    python3 checks/check_api.py
"""
import sys, warnings, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prep"))
warnings.filterwarnings("ignore")

ok = bad = 0
def chk(label, cond, note=""):
    global ok, bad
    ok, bad = (ok + 1, bad) if cond else (ok, bad + 1)
    print(f"  {'✅' if cond else '❌'} {label} {note}")


# ── 1. import 발자국 — 다른 것을 import 하기 전에 본다 ──────────────────
import api.main as api                                      # noqa: E402

print("[배포에 가서는 안 되는 것]")
새어든것 = sorted({m for m in sys.modules if m.split(".")[0] in ("sklearn", "scipy", "data")})
chk("sklearn·scipy·data 가 안 올라왔다", not 새어든것, f"({새어든것})" if 새어든것 else "")

from fastapi.testclient import TestClient                    # noqa: E402
import model as M                                            # noqa: E402

정상 = dict(age=52, sex="남", height_cm=172.0, weight_kg=78.0, dm_dx="없다",
            dm_family="없다", smoked_ever="있다", smoking_now="매일",
            htn_dx="있다", htn_med="복용", dyslip_dx="없다", dyslip_med=None,
            drink_freq="주2-3회", binge_freq="월1회")

with TestClient(api.app) as c:
    print("\n[준비 상태]")
    h = c.get("/healthz")
    chk("/healthz 200", h.status_code == 200, f"({h.status_code})")
    j = h.json()
    chk("ready=True", j.get("ready") is True)
    chk("모델 버전과 코드 해시를 돌려준다",
        bool(j.get("모델")) and bool(j.get("학습 코드 해시")),
        f"({j.get('모델')} · 해시 {len(j.get('학습 코드 해시') or {})}개)")
    chk("준비까지 걸린 시간을 따로 남긴다", isinstance(j.get("준비까지"), (int, float)),
        f"({j.get('준비까지')}ms)")

    print("\n[정상 예측]")
    r = c.post("/api/predict", json=정상)
    chk("200", r.status_code == 200, f"({r.status_code})")
    p = r.json()
    chk("eligible=True · 확률이 0~1", p.get("eligible") is True and 0 < p["probability"] < 1,
        f"({p.get('probability')})")

    # 같은 답을 파이썬에서 직접 넣으면 같은 확률이어야 한다
    import app_input as A
    직접 = float(M.onnx_predict(api.ONNX, A.to_model(정상), M.load_meta()["입력"])[0])
    chk("API 확률 = 직접 계산한 확률", abs(p["probability"] - round(직접, 6)) < 1e-9,
        f"(직접 {직접:.6f})")

    print("\n[적용 대상이 아니면 — 422, 확률 칸이 아예 없어야 한다]")
    for why, a in [("당뇨 진단 있음", {**정상, "dm_dx": "있다"}),
                   ("당뇨 진단 불명", {**정상, "dm_dx": "모른다"}),
                   ("19세 미만",      {**정상, "age": 18}),
                   ("임신 중",        {**정상, "sex": "여", "pregnant": "예"})]:
        r = c.post("/api/predict", json=a)
        b = r.json()
        chk(f"{why} → 422", r.status_code == 422, f"({r.status_code})")
        chk(f"{why} → 확률 칸이 없다",
            "probability" not in b and b.get("eligible") is False,
            f"(칸: {sorted(b)})")
        chk(f"{why} → 이유를 설명한다", bool(b.get("reason")), f"({str(b.get('reason'))[:40]}…)")

    print("\n[입력이 틀리면 — 400. 422 와 가른다]")
    for why, body in [("보기 밖의 답", {**정상, "drink_freq": "매일"}),
                      ("칸을 빼먹음", {k: v for k, v in 정상.items() if k != "sex"}),
                      ("성별이 보기 밖", {**정상, "sex": "남자"})]:
        r = c.post("/api/predict", json=body)
        chk(f"{why} → 400", r.status_code == 400, f"({r.status_code})")
        chk(f"{why} → 확률 칸이 없다", "probability" not in r.json())

    r = c.post("/api/predict", content=b"not json")
    chk("JSON 이 아니면 400", r.status_code == 400, f"({r.status_code})")
    r = c.post("/api/predict", json=[1, 2, 3])
    chk("객체가 아니면 400", r.status_code == 400, f"({r.status_code})")

    print("\n[준비되지 않았으면 확률을 주지 않는다]")
    saved = dict(api.STATE)
    api.STATE.update(ready=False, why="일부러 망가뜨렸다")
    try:
        chk("/healthz 503", c.get("/healthz").status_code == 503)
        r = c.post("/api/predict", json=정상)
        chk("/api/predict 503", r.status_code == 503, f"({r.status_code})")
        chk("확률 칸이 없다", "probability" not in r.json())
    finally:
        api.STATE.clear(); api.STATE.update(saved)

    print("\n[검산이 실패하면 준비 완료라고 하지 않는다]")
    real = M.load_meta
    M.load_meta = lambda *a, **k: {**real(), "검산용 기대 확률":
                                   [x + 1e-3 for x in real()["검산용 기대 확률"]]}
    try:
        api._warm()
        chk("확률이 어긋나면 ready=False", api.STATE["ready"] is False,
            f"({str(api.STATE['why'])[:50]})")
    finally:
        M.load_meta = real
        api._warm()
    chk("되돌리면 다시 ready=True", api.STATE["ready"] is True)

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

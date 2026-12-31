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
import api.index as api                                      # noqa: E402

# 저장은 **요청을 하나라도 보내기 전에** 가로챈다. 예전에는 아래 [저장소를 채우지
# 못하게] 절에서야 바꿔서, 그 앞의 예측 요청들이 진짜로 남았다 — 운영 열쇠가 걸린
# 셸이면 Upstash 에, 아니면 data/log 에. 시험 줄이 실제 기록에 섞이면 읽을 때
# 가려낼 표시가 없다. 아래쪽 쓰기 함수 둘은 덫이다: 이 가로채기가 빠지면 맨 끝
# 검사가 실패한다.
남긴것, 샌저장 = [], []
api.S.save_record = lambda 종류, 내용: (남긴것.append((종류, 내용)), "시험")[1]
api.S._push_upstash = lambda 열쇠, 줄: (샌저장.append(열쇠), False)[1]
api.S._append_file = lambda 열쇠, 줄: (샌저장.append(열쇠), False)[1]

print("[배포에 가서는 안 되는 것]")
새어든것 = sorted({m for m in sys.modules if m.split(".")[0] in ("sklearn", "scipy", "data")})
chk("sklearn·scipy·data 가 안 올라왔다", not 새어든것, f"({새어든것})" if 새어든것 else "")

from fastapi.testclient import TestClient                    # noqa: E402
import model as M                                            # noqa: E402

정상 = dict(age=52, sex="남", height_cm=172.0, weight_kg=78.0, dm_dx="없다",
            dm_family="없다", smoked_ever="있다", smoking_now="매일",
            htn_dx="있다", htn_med="복용", dyslip_dx="없다", dyslip_med=None,
            drink_freq="주2-3회", binge_freq="월1회")

# raise_server_exceptions=False 로 둔다. 기본값이면 서버 안의 예외가 그대로
# 올라와 테스트가 터지므로, **500 이 나는 것을 볼 수 없다.**
with TestClient(api.app, raise_server_exceptions=False) as c:
    print("\n[준비 상태]")
    h = c.get("/api/healthz")
    chk("/api/healthz 200", h.status_code == 200, f"({h.status_code})")
    j = h.json()
    chk("ready=True", j.get("ready") is True)
    chk("모델 버전과 코드 해시를 돌려준다",
        bool(j.get("모델")) and bool(j.get("학습 코드 해시")),
        f"({j.get('모델')} · 해시 {len(j.get('학습 코드 해시') or {})}개)")
    chk("준비까지 걸린 시간을 따로 남긴다", isinstance(j.get("준비까지"), (int, float)),
        f"({j.get('준비까지')}ms)")
    # 상태 코드만 보면 이름이 바뀐 것을 놓친다 — 응답 항목 전체를 못 박는다 (계약 4절)
    버전 = {"모델", "만든 날", "학습 코드 해시", "입력"}
    chk("/api/healthz 의 응답 항목이 그대로다", set(j) == {"ready", "준비까지"} | 버전, f"({sorted(j)})")
    옛 = c.post("/api/predict", json=정상).json()
    chk("/api/predict 의 응답 항목이 그대로다", set(옛) == {"eligible", "probability"} | 버전,
        f"({sorted(옛)})")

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

    print("\n[정적 화면과 API 가 겹치지 않는다]")
    # StaticFiles mount 가 API 라우트보다 **뒤에** 선언돼야 한다. 순서를 바꾸면
    # /api/predict 가 정적 파일 쪽으로 먹힌다 — D-061.
    r = c.get("/")
    chk("/ 가 HTML 을 내준다", r.status_code == 200 and "text/html" in r.headers.get("content-type", ""),
        f"({r.status_code} · {len(r.content)}b)")
    # 첫 화면이 아니라 확률이 나오는 결과 카드에 있어야 한다 (docs/app_script.md)
    한계 = r.text.count("    limits: ")
    chk("결과 카드마다 '이 결과는 진단이 아니에요' 가 있다",
        한계 > 0 and r.text.count("이 결과는 진단이 아니에요.") == 한계, f"({한계}장)")
    chk("/api/healthz 가 정적에 먹히지 않는다", c.get("/api/healthz").status_code == 200)
    chk("/api/predict 가 정적에 먹히지 않는다",
        c.post("/api/predict", json=정상).status_code == 200)
    chk("없는 경로는 404", c.get("/없는페이지").status_code == 404)

    print("\n[500 이 새지 않는다 — 전부 400]")
    # 빠진 칸과 JSON 의 아무 타입. 전에는 a[dx_key] 가 KeyError 를, _pick 의
    # `value not in table` 이 unhashable TypeError 를 내서 500 이 나갔다 — D-057.
    없애볼칸 = ["age", "sex", "height_cm", "weight_kg", "dm_dx", "dm_family",
                "smoked_ever", "smoking_now", "htn_dx", "htn_med",
                "dyslip_dx", "drink_freq", "binge_freq"]
    세다 = 0
    for k in 없애볼칸:
        r = c.post("/api/predict", json={x: v for x, v in 정상.items() if x != k})
        세다 += (r.status_code == 400)
    chk(f"칸을 하나씩 빼면 전부 400", 세다 == len(없애볼칸),
        f"({세다}/{len(없애볼칸)})")

    # JSON 정수는 자리수 제한이 없다. float() 가 내는 OverflowError 는
    # ValueError 가 아니어서 전에는 500 이 나갔다 — D-057.
    세다 = 0
    for k in ("age", "height_cm", "weight_kg"):
        for v in (10**400, -(10**400), 10**500):
            r = c.post("/api/predict", json={**정상, k: v})
            세다 += (r.status_code == 400)
    chk("아주 큰 JSON 정수도 400", 세다 == 9, f"({세다}/9)")

    이상한값 = [["남"], {"a": 1}, True, None, 3.14, [], {}]
    세다 = 0
    for k in ("sex", "dm_dx", "drink_freq", "smoked_ever"):
        for v in 이상한값:
            r = c.post("/api/predict", json={**정상, k: v})
            세다 += (r.status_code == 400)
    chk("배열·딕셔너리·불리언을 넣으면 전부 400", 세다 == 4 * len(이상한값),
        f"({세다}/{4*len(이상한값)})")

    print("\n[체질량지수 — 확률 1.0 이 나가지 않는다]")
    # 범주형은 handle_unknown="error" 가 지키지만 연속형에는 그런 장치가 없다.
    # 키 1cm → BMI 780,000 → 시그모이드 포화 → 확률 1.0 이 200 으로 나갔다.
    for ht, wt, want, why in [(1.0, 78.0, 400, "키가 물리적으로 불가능"),
                              (0.01, 78.0, 400, "키가 0 에 가까움"),
                              (300.0, 78.0, 400, "키가 너무 큼"),
                              (172.0, 5.0, 400, "몸무게가 불가능"),
                              (150.0, 200.0, 422, "BMI 88.9 — 학습 범위 밖"),
                              (200.0, 40.0, 422, "BMI 10.0 — 학습 범위 밖"),
                              (172.0, 78.0, 200, "정상")]:
        r = c.post("/api/predict", json={**정상, "height_cm": ht, "weight_kg": wt})
        b = r.json()
        chk(f"{why} → {want}", r.status_code == want, f"({r.status_code})")
        if want != 200:
            chk(f"{why} → 확률 칸이 없다", "probability" not in b)
    r = c.post("/api/predict", json={**정상, "height_cm": 1.0})
    chk("확률 1.0 이 나가지 않는다", r.json().get("probability") is None)

    r = c.post("/api/predict", content=b"not json")
    chk("JSON 이 아니면 400", r.status_code == 400, f"({r.status_code})")
    r = c.post("/api/predict", json=[1, 2, 3])
    chk("객체가 아니면 400", r.status_code == 400, f"({r.status_code})")

    print("\n[준비되지 않았으면 확률을 주지 않는다]")
    saved = dict(api.STATE)
    api.STATE.update(ready=False, why="일부러 망가뜨렸다")
    try:
        chk("/api/healthz 503", c.get("/api/healthz").status_code == 503)
        r = c.post("/api/predict", json=정상)
        chk("/api/predict 503", r.status_code == 503, f"({r.status_code})")
        chk("확률 칸이 없다", "probability" not in r.json())
    finally:
        api.STATE.clear(); api.STATE.update(saved)

    print("\n[시작 검산이 망가진 메타데이터를 통과시키지 않는다]")
    # NaN 이 가장 위험하다 — abs(got-want).max() 가 NaN 이면 `NaN >= TOL` 이
    # False 라서 "틀리면 멈춘다" 가 "모르면 통과한다" 로 뒤집힌다 — D-057.
    real = M.load_meta
    깨뜨리기 = {
        "확률을 1e-3 틀기":   lambda m: {**m, "검산용 기대 확률": [x + 1e-3 for x in m["검산용 기대 확률"]]},
        "기대값에 NaN":       lambda m: {**m, "검산용 기대 확률": [float("nan")] + m["검산용 기대 확률"][1:]},
        "기대값에 inf":       lambda m: {**m, "검산용 기대 확률": [float("inf")] + m["검산용 기대 확률"][1:]},
        "한 줄만 남기기":      lambda m: {**m, "검산용 입력": m["검산용 입력"][:1],
                                          "검산용 기대 확률": m["검산용 기대 확률"][:1]},
        "기대값 칸 지우기":    lambda m: {k: v for k, v in m.items() if k != "검산용 기대 확률"},
        "입력 칸 지우기":      lambda m: {k: v for k, v in m.items() if k != "검산용 입력"},
    }
    for why, f in 깨뜨리기.items():
        M.load_meta = lambda *a, **k: f(real())
        try:
            api._warm()
            chk(f"{why} → ready=False", api.STATE["ready"] is False,
                f"({str(api.STATE['why'])[:48]})" if not api.STATE["ready"] else "❌ 통과시킨다")
            if not api.STATE["ready"]:
                chk(f"{why} → /api/healthz 503", c.get("/api/healthz").status_code == 503)
        finally:
            M.load_meta = real
    api._warm()
    chk("되돌리면 다시 ready=True", api.STATE["ready"] is True)

# ── 저장소를 채우지 못하게 막나 ──────────────────────────────────────────
# 예전에는 받은 것을 그대로 남겼다 — 설문에 없는 키도, 거절한 요청도. 누구나
# 큰 덩어리를 보내 저장소를 채울 수 있었다. 상한과 키 목록 **둘 다** 본다.
print("\n[저장소를 채우지 못하게]")
남긴것.clear()

for 길 in ("/api/predict", "/api/event"):
    큰것 = {"sid": "s1", "event": "start", "쓰레기": "x" * 5000}
    r = c.post(길, json=큰것)
    chk(f"{길} 가 큰 본문을 막는다", r.status_code == 413, f"({r.status_code})")
    몸 = ('{"sid":"s1","event":"start","x":"' + "y" * 5000 + '"}').encode()
    r = c.post(길, content=iter([몸]),                             # content-length 없이
               headers={"Content-Type": "application/json"})
    chk(f"{길} 가 길이 머리 없이도 막는다", r.status_code == 413, f"({r.status_code})")
chk("막은 것은 남기지 않았다", not 남긴것, f"({len(남긴것)}줄)")

남긴것.clear()
섞인것 = {**정상, "sid": "s2", "몰래": "aaa", "x-forwarded-for": "1.2.3.4", "주민번호": "900101"}
r = c.post("/api/predict", json=섞인것)
chk("설문 칸이 섞여 있어도 예측은 된다", r.status_code == 200, f"({r.status_code})")
남은답 = 남긴것[-1][1]["answers"] if 남긴것 else {}
샌키 = [k for k in ("몰래", "x-forwarded-for", "주민번호") if k in 남은답]
chk("설문에 없는 키는 저장하지 않는다", not 샌키, f"(샜다: {샌키})" if 샌키 else "")
chk("버린 칸은 수만 남긴다", 남은답.get("dropped_count") == 3, f"({남은답.get('dropped_count')})")
샌값 = [v for v in ("aaa", "1.2.3.4", "900101") if v in str(남긴것[-1][1])]
chk("버린 칸의 값이 어디에도 없다", not 샌값, f"(샜다: {샌값})" if 샌값 else "")

남긴것.clear()
r = c.post("/api/predict", json={**정상, "sid": "s3"})
chk("설문 칸만 보내면 dropped_count가 없다",
    "dropped_count" not in 남긴것[-1][1]["answers"], f"({남긴것[-1][1]['answers'].get('dropped_count')})")

print("\n[검산이 실제 기록을 더럽히지 않는다]")
chk("Upstash·data/log 에 한 줄도 가지 않았다", not 샌저장, f"({샌저장})" if 샌저장 else "")

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

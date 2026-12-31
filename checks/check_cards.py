"""카드 셋을 돌려주는 `/api/cards` 가 계약대로 응답하는지 확인한다.

계약은 `docs/api_contract_cards.md`. 8절 「꼭 확인할 경우」를 그대로 옮긴 것이
이 파일이고, 여기서 규칙을 새로 짓지 않는다.

보는 것 다섯.
  1. **한 카드의 차단 사유가 다른 카드를 죽이지 않나** — 지질의 차단 사유인
     `dyslip_dx` 가 당뇨·요산의 필수 입력이다. 순서를 거꾸로 짜면 셋 다 죽는다.
  2. **상태 코드 세 줄** — ok 가 하나라도 있으면 200, 전부 ineligible 이면 422,
     그 밖에 ok 가 0 이면 503.
  3. **모델 하나가 죽어도 나머지가 도나** — 그리고 옛 경로는 여전히 503 인가.
  4. **숨긴 확률이 화면에 새지 않나** — 70세 이상 여성의 요산. 기록에는 남는다.
  5. **옛 경로를 건드리지 않았나** — `/api/predict` 는 한 글자도 달라지면 안 된다.

    python3 checks/check_cards.py
"""
import re, sys, warnings, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prep"))
warnings.filterwarnings("ignore")

ok = bad = 0
def chk(label, cond, note=""):
    global ok, bad
    ok, bad = (ok + 1, bad) if cond else (ok, bad + 1)
    print(f"  {'✅' if cond else '❌'} {label} {note}")


import api.index as api                                      # noqa: E402

# 저장은 **요청을 하나라도 보내기 전에** 가로챈다 — check_api.py 와 같은 이유다.
남긴것, 샌저장 = [], []
api.S.save_record = lambda 종류, 내용: (남긴것.append((종류, 내용)), "시험")[1]
api.S._push_upstash = lambda 열쇠, 줄: (샌저장.append(열쇠), False)[1]
api.S._append_file = lambda 열쇠, 줄: (샌저장.append(열쇠), False)[1]

from fastapi.testclient import TestClient                    # noqa: E402

남자 = dict(sid="chk", age=52, sex="남", height_cm=172.0, weight_kg=78.0,
          dm_dx="없다", dm_family="없다", smoked_ever="있다", smoking_now="매일",
          htn_dx="있다", htn_med="복용", dyslip_dx="없다",
          drink_freq="주2-3회", binge_freq="월1회")
여자 = {**남자, "sex": "여", "pregnant": "아니오"}


def post_cards(cl, 답):
    r = cl.post("/api/cards", json=답)
    return r, (r.json() if r.headers.get("content-type", "").startswith("application/json") else {})


def card_statuses(d):
    return {c["id"]: c["status"] for c in d.get("cards", [])}


with TestClient(api.app) as cl:
    print("[등록된 셋이 다 준비됐나]")
    for i, m in api.MODELS.items():
        chk(f"{i} 준비 완료", m["ok"], m["why"] or "")

    print("\n[아무 데도 안 걸리는 사람]")
    r, d = post_cards(cl, 남자)
    chk("200 이다", r.status_code == 200, f"({r.status_code})")
    chk("schema_version 이 2 다", d.get("schema_version") == 2)
    chk("Cache-Control 이 no-store 다",
        r.headers.get("cache-control") == "no-store", f"({r.headers.get('cache-control')})")
    chk("셋 다 ok", card_statuses(d) == {"dm": "ok", "lipid": "ok", "uric": "ok"})
    chk("카드 순서가 등록 순서다", [c["id"] for c in d["cards"]] == ["dm", "lipid", "uric"])
    chk("라벨이 병 이름이 아니다",
        [c["label"] for c in d["cards"]] == ["혈당", "혈중 지질", "요산"])
    chk("확률이 셋 다 0~1 이다", all(0 < c["probability"] < 1 for c in d["cards"]))
    chk("ok 카드에 사유가 없다", all(c["reason"] is None for c in d["cards"]))

    print("\n[한 카드가 막혀도 나머지는 산다]")
    r, d = post_cards(cl, {**남자, "dm_dx": "있다"})
    chk("당뇨 진단 → 200", r.status_code == 200, f"({r.status_code})")
    chk("당뇨만 막힌다", card_statuses(d) == {"dm": "ineligible", "lipid": "ok", "uric": "ok"})
    chk("막힌 카드에 확률이 없다", d["cards"][0]["probability"] is None)
    chk("막힌 카드에 사유가 있다", bool(d["cards"][0]["reason"]))

    r, d = post_cards(cl, {**남자, "dm_dx": "모른다"})
    chk("당뇨 진단 모름 → 당뇨만 막힌다", card_statuses(d)["dm"] == "ineligible" and
        card_statuses(d)["uric"] == "ok")

    # **이것이 1판의 가장 큰 결함을 막는 검사다.** `dyslip_dx` 는 지질의 차단
    # 사유이면서 당뇨·요산의 필수 입력이다. 게이트를 변환보다 앞에 두면 셋 다 죽는다.
    r, d = post_cards(cl, {**남자, "dyslip_dx": "있다", "dyslip_med": "안함"})
    chk("이상지질 진단 → 지질만 막힌다",
        card_statuses(d) == {"dm": "ok", "lipid": "ineligible", "uric": "ok"})
    chk("  그래도 당뇨·요산 확률은 나온다",
        d["cards"][0]["probability"] and d["cards"][2]["probability"])

    r, d = post_cards(cl, {**남자, "dyslip_dx": "있다", "dyslip_med": "복용"})
    chk("콜레스테롤 약 → 지질만 막힌다", card_statuses(d)["lipid"] == "ineligible")

    r, d = post_cards(cl, {**남자, "dm_dx": "있다", "dyslip_dx": "있다", "dyslip_med": "안함"})
    chk("둘이 막혀도 요산 하나로 200",
        r.status_code == 200 and card_statuses(d)["uric"] == "ok")

    print("\n[안내 — 당뇨 진단자의 지질 카드]")
    r, d = post_cards(cl, {**남자, "dm_dx": "있다"})
    chk("지질 카드에 안내 코드가 실린다", d["cards"][1]["notice"] == "dm_annual_lipid")
    chk("  글자가 아니라 코드다", "권고" not in str(d["cards"]),
        "글자는 화면이 가진다 — 계약 4절")
    chk("  막힌 당뇨 카드에는 안내가 없다", d["cards"][0]["notice"] is None)
    chk("  요산 카드에도 없다", d["cards"][2]["notice"] is None)
    for 답 in ("없다", "모른다"):
        r, d = post_cards(cl, {**남자, "dm_dx": 답})
        chk(f"당뇨 진단 '{답}' 이면 안내가 없다", d["cards"][1]["notice"] is None)
    r, d = post_cards(cl, {**남자, "dm_dx": "있다", "dyslip_dx": "있다", "dyslip_med": "복용"})
    chk("지질 카드가 막히면 안내도 없다",
        card_statuses(d)["lipid"] == "ineligible" and d["cards"][1]["notice"] is None)
    chk("모든 카드가 notice 열쇠를 갖는다",
        all("notice" in c for c in d["cards"]), "화면이 없는 열쇠를 읽지 않게")

    print("\n[전부 막히면 422]")
    for 이름, 답 in [("19세 미만", {**남자, "age": 18}),
                   ("임신", {**여자, "pregnant": "예"}),
                   ("임신 모름", {**여자, "pregnant": "모른다"}),
                   ("체질량지수 밖", {**남자, "weight_kg": 260.0})]:
        r, d = post_cards(cl, 답)
        chk(f"{이름} → 422", r.status_code == 422, f"({r.status_code})")
        chk(f"  {이름} 은 셋 다 ineligible", set(card_statuses(d).values()) == {"ineligible"})
        chk(f"  {이름} 응답에 확률이 하나도 없다",
            all(c["probability"] is None for c in d["cards"]))
        chk(f"  {이름} 에 공통 사유가 하나 온다", bool(d.get("reason")))

    r, d = post_cards(cl, {**남자, "weight_kg": 260.0})
    chk("체질량지수 사유가 당뇨 지침을 가리키지 않는다",
        "대한당뇨병학회" not in (d.get("reason") or ""))

    print("\n[보기 밖 값은 요청 전체를 거절한다 — 400]")
    for field, val in [("sex", "남자"), ("dm_dx", "글쎄"), ("dyslip_dx", "모른다"),
                       ("age", "쉰둘"), ("height_cm", True)]:
        r, d = post_cards(cl, {**남자, field: val})
        chk(f"{field}={val!r} → 400", r.status_code == 400, f"({r.status_code})")
        chk(f"  {field} 응답에 cards 가 없다", "cards" not in d)

    print("\n[70세 이상 여성의 요산 확률은 화면에 안 간다]")
    for age, 숨김여부 in [(69, False), (70, True), (80, True)]:
        남긴것.clear()
        r, d = post_cards(cl, {**여자, "age": age})
        u = d["cards"][2]
        chk(f"여성 {age}세 · 상태는 ok", u["status"] == "ok")
        chk(f"  확률 {'없음' if 숨김여부 else '있음'}",
            (u["probability"] is None) == 숨김여부, f"({u['probability']})")
        chk(f"  사유 코드 {'있음' if 숨김여부 else '없음'}",
            (u["hidden_reason_code"] == "uric_low_70f") == 숨김여부,
            f"({u['hidden_reason_code']})")
        # 글자가 아니라 **코드**다. 글자는 화면이 가진다 — 계약 4절.
        chk("  글자가 아니라 코드다",
            not re.search(r"[가-힣]", u["hidden_reason_code"] or ""))
        # 보여주지 않는 것과 재지 않는 것은 다르다 — 기록에는 남아야 한다.
        적힌카드 = next(v for k, v in 남긴것 if k == "answers")["cards"]
        chk("  기록에는 확률이 남는다", 적힌카드[2]["computed_probability"] is not None)
        chk("  기록에 card_id 가 있다", 적힌카드[2]["card_id"] == "uric")
        chk("  기록의 입력에 null 이 없다 (prepare 뒤의 값)",
            all(v is not None for v in 적힌카드[2]["model_input"].values()))
    for age in (70, 80):
        r, d = post_cards(cl, {**남자, "age": age})
        chk(f"남성 {age}세는 확률이 나온다", d["cards"][2]["probability"] is not None)

    print("\n[모델 하나가 죽어도 나머지는 돈다]")
    성한것 = dict(api.MODELS["dm"])
    api.MODELS["dm"] = {**성한것, "ok": False, "why": "시험용으로 죽임", "meta": None}
    try:
        r, d = post_cards(cl, 남자)
        chk("당뇨가 죽어도 200", r.status_code == 200, f"({r.status_code})")
        chk("당뇨만 unavailable",
            card_statuses(d) == {"dm": "unavailable", "lipid": "ok", "uric": "ok"})
        chk("  사유가 온다", bool(d["cards"][0]["reason"]))
        chk("  나머지 확률은 나온다", d["cards"][1]["probability"] is not None)

        # 대상인 카드가 **모두** 장애면 503 이다 — ok 가 0 이지만 전부
        # ineligible 도 아니다. 1판은 이 경우를 정하지 않았다.
        r, d = post_cards(cl, {**남자, "dyslip_dx": "있다", "dyslip_med": "안함"})
        api.MODELS["uric"] = {**dict(api.MODELS["uric"]), "ok": False, "why": "시험", "meta": None}
        r, d = post_cards(cl, {**남자, "dyslip_dx": "있다", "dyslip_med": "안함"})
        chk("대상 카드가 모두 장애 → 503", r.status_code == 503, f"({r.status_code})")
        chk("  지질은 ineligible 로 남는다", card_statuses(d)["lipid"] == "ineligible")
    finally:
        api.MODELS["dm"] = 성한것
        api.MODELS["uric"] = api._load_and_verify("uric_risk_v1")
    chk("되돌린 뒤 셋 다 성하다", all(m["ok"] for m in api.MODELS.values()))

    print("\n[옛 경로를 건드리지 않았나]")
    r = cl.post("/api/predict", json=남자)
    chk("/api/predict 는 여전히 200", r.status_code == 200, f"({r.status_code})")
    옛 = r.json()
    chk("  eligible·probability 모양 그대로",
        옛.get("eligible") is True and 0 < 옛.get("probability", -1) < 1)
    chk("  cards 를 보내지 않는다", "cards" not in 옛)
    r = cl.post("/api/predict", json={**남자, "dyslip_dx": "있다", "dyslip_med": "안함"})
    chk("  옛 경로는 이상지질 진단을 막지 않는다", r.status_code == 200, f"({r.status_code})")

    api.STATE["ready"] = False
    try:
        chk("당뇨가 죽으면 옛 경로는 503",
            cl.post("/api/predict", json=남자).status_code == 503)
    finally:
        api.STATE["ready"] = True

    print("\n[이벤트의 card_id]")
    for 카드, 코드 in [("dm", 204), ("lipid", 204), ("uric", 204),
                     ("vitd", 400), ("", 204), (123, 400)]:
        몸 = {"sid": "chk", "event": "start"}
        if 카드 != "":
            몸["card_id"] = 카드
        chk(f"카드={카드!r} → {코드}",
            cl.post("/api/event", json=몸).status_code == 코드)
    남긴것.clear()
    cl.post("/api/event", json={"sid": "chk", "event": "start", "card_id": "lipid"})
    chk("기록에 card_id 가 남는다",
        next(v for k, v in 남긴것 if k == "events").get("card_id") == "lipid")

print("\n[검산이 실제 기록을 더럽히지 않는다]")
chk("저장 함수가 한 번도 안 불렸다", not 샌저장, f"({샌저장})" if 샌저장 else "")

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

"""`/api/event` 가 **정해둔 이름만** 받는지 확인한다.

이 엔드포인트는 왜 검산이 필요한가. 화면에서 보내는 이름과 서버가 받는 이름이
어긋나면, 서버는 400 을 돌려주지만 **화면은 그 응답을 보지 않는다**(일부러 그렇게
했다 — 통계 때문에 앱이 멈추면 안 된다). 그래서 어긋나도 아무 일도 안 일어나고,
우리는 **빈 통계를 모으면서 모으고 있다고 믿게** 된다. 두 쪽 이름을 맞대는 것이
이 파일의 전부다.

보는 것 넷.
  1. 화면의 관문 이름 == 서버의 `GATES` 목록 (양쪽을 서로 맞댄다)
  2. 화면의 질문 id   == 서버의 `ALLOWED_FIELDS` 목록
  3. 제대로 된 일은 204 로 받고, 실제로 기록된다
  4. **목록에 없는 것·자유 입력·범위 밖 숫자는 400** — 조용히 받지 않는다

    python3 checks/check_event.py
"""
import json, pathlib, re, sys, warnings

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
from fastapi.testclient import TestClient                    # noqa: E402

HTML = (ROOT / "public" / "index.html").read_text()
QJS = HTML.split("const Q = [")[1].split("\n];")[0]
GJS = HTML.split("function gate(A){")[1].split("\n  return null;")[0]

# ── 1. 관문 이름 ────────────────────────────────────────────────────────
print("[관문 이름이 양쪽에서 같나]")
화면관문 = set(re.findall(r'why:"([^"]+)"', GJS)) | set(
    re.findall(r'why:A\.\w+ === "[^"]*" \? "([^"]+)" : "([^"]+)"', GJS)[0]
    if re.search(r"why:A\.\w+ ===", GJS) else ())
서버관문 = set(api.GATES)
# 어긋나면 400 이 떨어지고 그 줄이 통째로 사라진다.
chk("관문 이름이 양쪽에서 같다", 화면관문 == 서버관문,
    f"(화면만 {sorted(화면관문 - 서버관문)} · 서버만 {sorted(서버관문 - 화면관문)})")

막는곳 = len(re.findall(r"return \{", GJS))
chk("관문 이름이 막는 곳마다 하나씩 있다", len(화면관문) >= 막는곳,
    f"(막는 곳 {막는곳} · 이름 {len(화면관문)})")

# ── 2. 질문 id ──────────────────────────────────────────────────────────
print("\n[질문 id 가 양쪽에서 같나]")
화면칸 = set(re.findall(r'id:"([a-z_0-9]+)"', QJS))
chk("화면의 질문 id 가 서버 목록과 같다", 화면칸 == set(api.ALLOWED_FIELDS),
    f"({len(api.ALLOWED_FIELDS)}개)" if 화면칸 == set(api.ALLOWED_FIELDS)
    else f"(화면만 {sorted(화면칸 - set(api.ALLOWED_FIELDS))} · 서버만 {sorted(set(api.ALLOWED_FIELDS) - 화면칸)})")
chk("떠남 이 가리킬 수 있는 자리에 질문 전부가 들어 있다",
    set(api.ALLOWED_FIELDS) <= set(api.ALLOWED_PLACES), f"({len(api.ALLOWED_PLACES)}곳)")

# ── 3. 제대로 된 일은 받는다 ────────────────────────────────────────────
print("\n[제대로 된 일]")
남긴것 = []
api.S.save_record = lambda 종류, 내용: (남긴것.append((종류, 내용)), "시험")[1]
c = TestClient(api.app)

for 무엇, 어디 in [("start", None), ("blocked", "bmi_range"), ("leave", "height_cm"),
                 ("leave", "blocked"), ("leave", "review")]:
    몸 = {"sid": "abc123XYZ-09", "event": 무엇, "depth": 3, "edit_count": 1}
    if 어디: 몸["place"] = 어디
    r = c.post("/api/event", json=몸)
    chk(f"{무엇}{'·' + 어디 if 어디 else ''} 를 받는다", r.status_code == 204,
        f"({r.status_code})")
chk("받은 것을 전부 남겼다", len(남긴것) == 5, f"({len(남긴것)}줄)")
chk("남긴 줄의 종류가 'events' 다", all(k == "events" for k, _ in 남긴것))
chk("남긴 줄에 sid·event 가 들어 있다",
    all({"sid", "event"} <= set(v) for _, v in 남긴것))
chk("접속 정보가 같이 남는다", all("connection" in v for _, v in 남긴것))

# 모든 관문 이름이 실제로 통과하나 — 목록만 같고 받지 못하면 의미가 없다
막힘통과 = [g for g in api.GATES
         if c.post("/api/event", json={"sid": "s1", "event": "blocked", "place": g}).status_code == 204]
chk("관문 이름 전부가 실제로 통과한다", len(막힘통과) == len(api.GATES),
    f"({len(막힘통과)}/{len(api.GATES)})")
칸통과 = [q for q in api.ALLOWED_FIELDS
        if c.post("/api/event", json={"sid": "s1", "event": "leave", "place": q}).status_code == 204]
chk("질문 id 전부가 실제로 통과한다", len(칸통과) == len(api.ALLOWED_FIELDS),
    f"({len(칸통과)}/{len(api.ALLOWED_FIELDS)})")

# ── 3-2. 새로 받는 세 가지 ──────────────────────────────────────────────
print("\n[열림·마침·의향]")
남긴것.clear()
좋은것 = [
    ("open", {"event": "open", "referral": {"q": "?s=kakao", "ref": "https://example.test/a"}}),
    ("열림 (유입 없이)", {"event": "open"}),
    ("finish", {"event": "finish", "dwell_seconds": {"age": 2.1, "dm_dx": 8.4},
             "edited_fields": ["weight_kg", "age"]}),
    ("마침 (빈 머문시간)", {"event": "finish", "dwell_seconds": {}, "edited_fields": []}),
]
for 이름, 몸 in 좋은것:
    r = c.post("/api/event", json={"sid": "s1", **몸})
    chk(f"{이름} 을 받는다", r.status_code == 204, f"({r.status_code})")
for v in api.INTENTS:
    r = c.post("/api/event", json={"sid": "s1", "event": "intent", "place": v})
    chk(f"의향 '{v}' 을 받는다", r.status_code == 204, f"({r.status_code})")
for v in api.RESULT_QUESTIONS:
    r = c.post("/api/event", json={"sid": "s1", "event": "question", "place": v})
    chk(f"물음 '{v}' 을 받는다", r.status_code == 204, f"({r.status_code})")

남 = 남긴것[2][1]
chk("머문시간이 소수 1자리로 남는다", 남["dwell_seconds"] == {"age": 2.1, "dm_dx": 8.4},
    f"({남.get('dwell_seconds')})")
chk("고친칸이 순서대로 남는다", 남["edited_fields"] == ["weight_kg", "age"], f"({남.get('edited_fields')})")
남긴것.clear()
c.post("/api/event", json={"sid": "s1", "event": "finish", "edited_fields": ["age", "age", "age"]})
chk("같은 칸을 두 번 고친 것이 합쳐지지 않는다",
    남긴것[-1][1]["edited_fields"] == ["age", "age", "age"], f"({남긴것[-1][1]['edited_fields']})")

남긴것.clear()
c.post("/api/event", json={"sid": "s1", "event": "open",
                           "referral": {"q": "?" + "x" * 400, "ref": "y" * 400}})
유 = 남긴것[-1][1]["referral"]
chk("유입을 200자로 자른다", len(유["q"]) == 200 and len(유["ref"]) == 200,
    f"(q {len(유['q'])} · ref {len(유['ref'])})")

막아야2 = [
    ("머문시간에 모르는 칸",   {"event": "finish", "dwell_seconds": {"몰래": 1.0}}),
    ("머문시간 값이 범위 밖",  {"event": "finish", "dwell_seconds": {"age": 3601}}),
    ("머문시간 값이 음수",     {"event": "finish", "dwell_seconds": {"age": -1}}),
    ("머문시간 값이 참거짓",   {"event": "finish", "dwell_seconds": {"age": True}}),
    ("머문시간 값이 글자",     {"event": "finish", "dwell_seconds": {"age": "2.1"}}),
    ("머문시간이 배열",       {"event": "finish", "dwell_seconds": [1, 2]}),
    ("고친칸에 모르는 칸",     {"event": "finish", "edited_fields": ["몰래"]}),
    ("고친칸이 너무 많다",     {"event": "finish", "edited_fields": ["age"] * 21}),
    ("고친칸이 딕셔너리",      {"event": "finish", "edited_fields": {"age": 1}}),
    ("유입에 다른 열쇠",       {"event": "open", "referral": {"q": "?a", "몰래": "x"}}),
    ("유입이 글자",           {"event": "open", "referral": "?s=kakao"}),
    ("열림인데 자리가 있다",    {"event": "open", "place": "age"}),
    ("마침인데 자리가 있다",    {"event": "finish", "place": "result"}),
    ("의향인데 자리가 질문",    {"event": "intent", "place": "age"}),
    ("의향인데 자리가 없다",    {"event": "intent"}),
    ("물음인데 모르는 것",      {"event": "question", "place": "혈압"}),
    ("물음인데 자리가 없다",    {"event": "question"}),
    ("물음인데 자리가 의향 값", {"event": "question", "place": "will_test"}),
]
for 이름, 몸 in 막아야2:
    r = c.post("/api/event", json={"sid": "s1", **몸})
    chk(f"{이름} 을 막는다", r.status_code == 400, f"({r.status_code})")

# ── 3-3. 건의 — 사람이 쓴 글이 들어오는 **유일한** 길 ───────────────────
print("\n[건의]")
남긴것.clear()
r = c.post("/api/suggest", json={"sid": "s1", "text": "  7번째에서 버튼이 안 눌려요  ",
                                 "place": "height_cm"})
chk("건의를 받는다", r.status_code == 200, f"({r.status_code})")
chk("종류가 'suggestions' 다", 남긴것[-1][0] == "suggestions", f"({남긴것[-1][0]})")
chk("앞뒤 공백을 떼고 글은 그대로 남는다",
    남긴것[-1][1]["text"] == "7번째에서 버튼이 안 눌려요", f"({남긴것[-1][1]['text']!r})")
chk("접속 정보가 같이 남는다", "connection" in 남긴것[-1][1])

정상저장 = api.S.save_record
api.S.save_record = lambda 종류, 내용: "log"          # 저장소가 죽어 내용이 버려진 때
r = c.post("/api/suggest", json={"sid": "s1", "text": "시험"})
chk("저장에 실패하면 받았다고 하지 않는다", r.status_code == 503, f"({r.status_code})")
api.S.save_record = 정상저장

긴글 = "가" * 1000                                   # 3000바이트 — 상한 안
r = c.post("/api/suggest", json={"sid": "s1", "text": 긴글})
chk("한글 1000자는 받는다", r.status_code == 200, f"({r.status_code})")
chk("자르지 않고 그대로 남는다", 남긴것[-1][1]["text"] == 긴글,
    f"({len(남긴것[-1][1]['text'])}자)")

전 = len(남긴것)
r = c.post("/api/suggest", json={"sid": "s1", "text": "가" * 2000})
chk("너무 긴 글은 413 이다", r.status_code == 413, f"({r.status_code})")
chk("413 이 이유를 말해준다", "너무" in str(r.json()), f"({r.json()})")
chk("막은 건의는 남기지 않는다", len(남긴것) == 전)

for 이름, 몸 in [("글이 없다", {"sid": "s1"}), ("글이 비었다", {"sid": "s1", "text": "   "}),
               ("글이 숫자", {"sid": "s1", "text": 123}),
               ("sid 가 한글", {"sid": "한글", "text": "ㅇㅇ"}),
               ("모르는 항목 이름", {"sid": "s1", "text": "ㅇㅇ", "어디": "age"}),
               ("모르는 자리", {"sid": "s1", "text": "ㅇㅇ", "place": "몰래"})]:
    r = c.post("/api/suggest", json=몸)
    chk(f"{이름} 을 막는다", r.status_code == 400, f"({r.status_code})")

# ── 3-4. 화면이 아직 안 왔는지 / 왔으면 맞는지 ──────────────────────────
print("\n[화면이 새 항목을 보내기 시작했나]")
새것 = {"open": '"open"' in HTML, "finish": '"finish"' in HTML, "intent": '"intent"' in HTML,
       "건의": "/api/suggest" in HTML}
온것 = [k for k, v in 새것.items() if v]
if not 온것:
    chk("화면 작업 대기 중 — 넷 다 아직 없다", True, "(43 세션 작업 중)")
else:
    chk("일부만 오지 않았다 (넷 다거나 하나도 없어야)", len(온것) == 4,
        f"(온 것 {온것})")
    화면의향 = set(re.findall(r'","(\w+)"\]', HTML.split("const INTENT = ")[1].split(";")[0]))
    chk("화면의 의향 값이 서버 목록과 같다", 화면의향 == set(api.INTENTS),
        f"(화면 {sorted(화면의향)})")

# ── 4. 목록에 없는 것은 안 받는다 ───────────────────────────────────────
print("\n[목록에 없는 것]")
막아야 = [
    ("sid 없음",            {"event": "start"}),
    ("sid 에 이상한 글자",   {"sid": "a<b>", "event": "start"}),
    ("sid 가 너무 길다",     {"sid": "x" * 37, "event": "start"}),
    ("sid 가 숫자",         {"sid": 12345, "event": "start"}),
    ("모르는 일",            {"sid": "s1", "event": "클릭"}),
    ("일 이 없다",           {"sid": "s1"}),
    ("막힘인데 자리가 질문",  {"sid": "s1", "event": "blocked", "place": "age"}),
    ("막힘인데 자리가 없다",  {"sid": "s1", "event": "blocked"}),
    ("떠남인데 자리가 관문",  {"sid": "s1", "event": "leave", "place": "bmi_range"}),
    ("시작인데 자리가 있다",  {"sid": "s1", "event": "start", "place": "age"}),
    ("자유 입력",            {"sid": "s1", "event": "leave", "place": "키 170 몸무게 74"}),
    ("깊이가 범위 밖",       {"sid": "s1", "event": "start", "depth": 100}),
    ("깊이가 음수",          {"sid": "s1", "event": "start", "depth": -1}),
    ("깊이가 참거짓",        {"sid": "s1", "event": "start", "depth": True}),
    ("모르는 항목 이름",      {"sid": "s1", "event": "start", "몰래": 1}),
    ("옛 한글 이름",          {"sid": "s1", "event": "finish", "머문시간": {"age": 1}}),
    ("깊이가 글자",          {"sid": "s1", "event": "start", "depth": "3"}),
]
for 이름, 몸 in 막아야:
    r = c.post("/api/event", json=몸)
    chk(f"{이름} 을 막는다", r.status_code == 400, f"({r.status_code})")

for 이름, 몸 in [("JSON 이 아닌 것", "not json"), ("객체가 아닌 것", json.dumps([1, 2]))]:
    r = c.post("/api/event", content=몸, headers={"Content-Type": "application/json"})
    chk(f"{이름} 을 막는다", r.status_code == 400, f"({r.status_code})")

전 = len(남긴것)
c.post("/api/event", json={"sid": "s1", "event": "클릭"})
chk("막은 것은 남기지 않는다", len(남긴것) == 전, f"({len(남긴것) - 전}줄 늘었다)")

# ── 5. 화면이 **언제** 보내나 — 이름만 맞아도 때를 틀리면 빈 통계가 쌓인다 ──
print("\n[화면이 보내는 때 (node)]")
import os, shutil, subprocess                                    # noqa: E402
if not shutil.which("node"):
    print("  ⏭  node 가 없어 건너뛴다 — checks/flow.js 를 직접 돌려야 한다")
else:
    r = subprocess.run(["node", str(ROOT / "checks" / "flow.js")],
                       capture_output=True, text=True, env={**os.environ, "FLOW_DUMP": "1"})
    셈 = re.search(r"(\d+)/(\d+) 통과", r.stdout)
    chk("흐름 시험이 통과한다", r.returncode == 0,
        f"({셈.group(0)})" if 셈 else f"(돌지 않았다: {r.stderr.strip().splitlines()[:1]})")
    if r.returncode != 0:
        print("\n".join("    " + l for l in r.stdout.splitlines() if "❌" in l))

    # 화면과 서버를 따로 보면 이름이 한쪽만 바뀐 것을 놓친다. 화면이 보낸 것을 그대로 넣는다.
    보낸 = re.search(r"^보낸 이벤트 (.*)$", r.stdout, re.M)
    보낸 = json.loads(보낸.group(1)) if 보낸 else []
    남긴것.clear()
    막힌 = [b for b in 보낸 if c.post("/api/event", json=b).status_code != 204]
    chk("화면이 보낸 것을 서버가 전부 받는다", 보낸 and not 막힌, f"({len(보낸)}줄 · 막힌 것 {막힌[:1]})")
    chk("화면이 보낸 항목이 하나도 빠지지 않고 남는다",
        len(남긴것) == len(보낸) and all(set(b) <= set(v) for b, (_, v) in zip(보낸, 남긴것)))
    chk("남긴 이름과 값에 한글이 없다",
        not re.search(r"[가-힣]", json.dumps(남긴것, ensure_ascii=False)))

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

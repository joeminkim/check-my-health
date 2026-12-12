"""`/api/event` 가 **정해둔 이름만** 받는지 확인한다.

이 엔드포인트는 왜 검산이 필요한가. 화면에서 보내는 이름과 서버가 받는 이름이
어긋나면, 서버는 400 을 돌려주지만 **화면은 그 응답을 보지 않는다**(일부러 그렇게
했다 — 통계 때문에 앱이 멈추면 안 된다). 그래서 어긋나도 아무 일도 안 일어나고,
우리는 **빈 통계를 모으면서 모으고 있다고 믿게** 된다. 두 쪽 이름을 맞대는 것이
이 파일의 전부다.

보는 것 넷.
  1. 화면의 관문 이름 == 서버의 `관문` 목록 (양쪽을 서로 맞댄다)
  2. 화면의 질문 id   == 서버의 `칸` 목록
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
서버관문 = set(api.관문)
chk("화면이 보내는 관문 이름이 서버 목록과 같다", 화면관문 == 서버관문,
    f"({len(서버관문)}개)" if 화면관문 == 서버관문
    else f"(화면만 {sorted(화면관문 - 서버관문)} · 서버만 {sorted(서버관문 - 화면관문)})")

막는곳 = len(re.findall(r"return \{", GJS))
chk("관문 이름이 막는 곳마다 하나씩 있다", len(화면관문) >= 막는곳,
    f"(막는 곳 {막는곳} · 이름 {len(화면관문)})")

# ── 2. 질문 id ──────────────────────────────────────────────────────────
print("\n[질문 id 가 양쪽에서 같나]")
화면칸 = set(re.findall(r'id:"([a-z_0-9]+)"', QJS))
chk("화면의 질문 id 가 서버 목록과 같다", 화면칸 == set(api.칸),
    f"({len(api.칸)}개)" if 화면칸 == set(api.칸)
    else f"(화면만 {sorted(화면칸 - set(api.칸))} · 서버만 {sorted(set(api.칸) - 화면칸)})")
chk("떠남 이 가리킬 수 있는 자리에 질문 전부가 들어 있다",
    set(api.칸) <= set(api.자리), f"({len(api.자리)}곳)")

# ── 3. 제대로 된 일은 받는다 ────────────────────────────────────────────
print("\n[제대로 된 일]")
남긴것 = []
api.S.기록 = lambda 종류, 내용: (남긴것.append((종류, 내용)), "시험")[1]
c = TestClient(api.app)

for 무엇, 어디 in [("시작", None), ("막힘", "체질량"), ("떠남", "height_cm"),
                 ("떠남", "막힘"), ("떠남", "확인")]:
    몸 = {"sid": "abc123XYZ-09", "무엇": 무엇, "깊이": 3, "고침": 1}
    if 어디: 몸["어디"] = 어디
    r = c.post("/api/event", json=몸)
    chk(f"{무엇}{'·' + 어디 if 어디 else ''} 를 받는다", r.status_code == 204,
        f"({r.status_code})")
chk("받은 것을 전부 남겼다", len(남긴것) == 5, f"({len(남긴것)}줄)")
chk("남긴 줄의 종류가 '일' 이다", all(k == "일" for k, _ in 남긴것))
chk("남긴 줄에 sid·무엇이 들어 있다",
    all({"sid", "무엇"} <= set(v) for _, v in 남긴것))
chk("접속 정보가 같이 남는다", all("접속" in v for _, v in 남긴것))

# 모든 관문 이름이 실제로 통과하나 — 목록만 같고 받지 못하면 의미가 없다
막힘통과 = [g for g in api.관문
         if c.post("/api/event", json={"sid": "s1", "무엇": "막힘", "어디": g}).status_code == 204]
chk("관문 이름 전부가 실제로 통과한다", len(막힘통과) == len(api.관문),
    f"({len(막힘통과)}/{len(api.관문)})")
칸통과 = [q for q in api.칸
        if c.post("/api/event", json={"sid": "s1", "무엇": "떠남", "어디": q}).status_code == 204]
chk("질문 id 전부가 실제로 통과한다", len(칸통과) == len(api.칸),
    f"({len(칸통과)}/{len(api.칸)})")

# ── 4. 목록에 없는 것은 안 받는다 ───────────────────────────────────────
print("\n[목록에 없는 것]")
막아야 = [
    ("sid 없음",            {"무엇": "시작"}),
    ("sid 에 이상한 글자",   {"sid": "a<b>", "무엇": "시작"}),
    ("sid 가 너무 길다",     {"sid": "x" * 37, "무엇": "시작"}),
    ("sid 가 숫자",         {"sid": 12345, "무엇": "시작"}),
    ("모르는 일",            {"sid": "s1", "무엇": "클릭"}),
    ("일 이 없다",           {"sid": "s1"}),
    ("막힘인데 자리가 질문",  {"sid": "s1", "무엇": "막힘", "어디": "age"}),
    ("막힘인데 자리가 없다",  {"sid": "s1", "무엇": "막힘"}),
    ("떠남인데 자리가 관문",  {"sid": "s1", "무엇": "떠남", "어디": "체질량"}),
    ("시작인데 자리가 있다",  {"sid": "s1", "무엇": "시작", "어디": "age"}),
    ("자유 입력",            {"sid": "s1", "무엇": "떠남", "어디": "키 170 몸무게 74"}),
    ("깊이가 범위 밖",       {"sid": "s1", "무엇": "시작", "깊이": 100}),
    ("깊이가 음수",          {"sid": "s1", "무엇": "시작", "깊이": -1}),
    ("깊이가 참거짓",        {"sid": "s1", "무엇": "시작", "깊이": True}),
    ("깊이가 글자",          {"sid": "s1", "무엇": "시작", "깊이": "3"}),
]
for 이름, 몸 in 막아야:
    r = c.post("/api/event", json=몸)
    chk(f"{이름} 을 막는다", r.status_code == 400, f"({r.status_code})")

for 이름, 몸 in [("JSON 이 아닌 것", "not json"), ("객체가 아닌 것", json.dumps([1, 2]))]:
    r = c.post("/api/event", content=몸, headers={"Content-Type": "application/json"})
    chk(f"{이름} 을 막는다", r.status_code == 400, f"({r.status_code})")

전 = len(남긴것)
c.post("/api/event", json={"sid": "s1", "무엇": "클릭"})
chk("막은 것은 남기지 않는다", len(남긴것) == 전, f"({len(남긴것) - 전}줄 늘었다)")

# ── 5. 화면이 **언제** 보내나 — 이름만 맞아도 때를 틀리면 빈 통계가 쌓인다 ──
print("\n[화면이 보내는 때 (node)]")
import shutil, subprocess                                    # noqa: E402
if not shutil.which("node"):
    print("  ⏭  node 가 없어 건너뛴다 — checks/flow.js 를 직접 돌려야 한다")
else:
    r = subprocess.run(["node", str(ROOT / "checks" / "flow.js")],
                       capture_output=True, text=True)
    셈 = re.search(r"(\d+)/(\d+) 통과", r.stdout)
    chk("흐름 시험이 통과한다", r.returncode == 0,
        f"({셈.group(0)})" if 셈 else f"(돌지 않았다: {r.stderr.strip().splitlines()[:1]})")
    if r.returncode != 0:
        print("\n".join("    " + l for l in r.stdout.splitlines() if "❌" in l))

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

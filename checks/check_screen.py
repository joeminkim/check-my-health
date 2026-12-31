"""화면(public/index.html)이 파이썬 쪽 규칙과 어긋나지 않는지 본다.

화면은 **같은 규칙을 두 번 적는다.** 적용 범위와 보기 목록이 JS 에도 있고
파이썬에도 있다. 두 벌을 둔 이유는 하나다 — 화면에서 막으면 대화가 그 자리에서
멈추고, 서버에서 막는 것은 최종 관문이다. 그래서 **벌어지면 반드시 알아야 한다.**
벌어지면 화면은 통과시키고 서버가 400/422 를 내서, 사용자는 왜 막혔는지 모른다.

보는 것 여섯.
  ① 적용 범위 숫자 (나이·체질량지수·키·몸무게)
  ② 보기 목록 — 질문마다 JS 가 보내는 값의 집합이 파이썬 표의 열쇠와 **같은지**
  ③ 질문 id 가 파이썬이 읽는 칸 이름과 같은지
  ④ 결과 화면에 비교 문장이 없고, 눌러서 묻는 것이 서버와 맞는지
  ⑤ 카드 셋의 글과 기준이 등록표와 맞는지
  ⑥ 링크 미리보기

실행:  python3 checks/check_screen.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prep"))

import app_input as AI                                        # noqa: E402
from model import AGE_CAP, BMI_RANGE                          # noqa: E402

HTML = (ROOT / "public" / "index.html").read_text()

ok = bad = 0


def chk(label, cond, note=""):
    global ok, bad
    if cond:
        ok += 1
    else:
        bad += 1
        print(f"  ✗ {label}" + (f" — {note}" if note else ""))


def js_num(name):
    m = re.search(rf"\b{name}\s*=\s*(-?[\d.]+)", HTML)
    assert m, f"{name} 을 화면에서 못 찾았다"
    return float(m.group(1))


def js_pair(name):
    m = re.search(rf"\b{name}\s*=\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]", HTML)
    assert m, f"{name} 을 화면에서 못 찾았다"
    return (float(m.group(1)), float(m.group(2)))


# ── ① 적용 범위 ──────────────────────────────────────────────────────
chk("나이 하한이 같다", js_num("MIN_AGE") == AI.MIN_AGE,
    f"화면 {js_num('MIN_AGE')} vs 파이썬 {AI.MIN_AGE}")
chk("체질량지수 범위가 같다",
    (js_num("BMI_LO"), js_num("BMI_HI")) == BMI_RANGE,
    f"화면 {(js_num('BMI_LO'), js_num('BMI_HI'))} vs 파이썬 {BMI_RANGE}")
chk("키 범위가 같다", js_pair("HT") == AI.HT_RANGE)
chk("몸무게 범위가 같다", js_pair("WT") == AI.WT_RANGE)
chk("나이 상한을 화면이 막지 않는다", js_num("AGE_MAX") > AGE_CAP,
    "80 을 넘는 사람도 받아야 한다 — 상한은 서버가 80 으로 자른다 (D-050)")

# ── ② 질문마다 보기 집합 ─────────────────────────────────────────────
# 화면의 질문 한 덩어리씩 자른다. `{id:"xxx"` 로 시작하는 것만 질문이다.
QJS = HTML.split("const Q = [")[1].split("\n];")[0]
blocks = {}
for part in QJS.split('{id:"')[1:]:
    qid = part[:part.index('"')]
    blocks[qid] = part

VOCAB = {                       # 질문 id → 파이썬 쪽 보기 표
    "sex": AI.SEX, "dm_dx": AI.DM_DX, "pregnant": AI.PREG,
    "dm_family": AI.FAMILY, "smoked_ever": AI.EVER, "smoking_now": AI.NOW,
    "htn_dx": AI.YESNO, "dyslip_dx": AI.YESNO,
    "htn_med": AI.MED, "dyslip_med": AI.MED,
    "drink_freq": AI.DRINK, "binge_freq": AI.BINGE,
}
for qid, table in VOCAB.items():
    chk(f"{qid} 질문이 화면에 있다", qid in blocks)
    if qid not in blocks:
        continue
    sent = set(re.findall(r'\["[^"]*","([^"]+)"\]', blocks[qid]))
    chk(f"{qid} 보기가 같다", sent == set(table),
        f"화면만 {sorted(sent - set(table))} · 파이썬만 {sorted(set(table) - sent)}")

for qid in ("age", "height_cm", "weight_kg"):
    chk(f"{qid} 는 직접 입력이다", f'"{qid}"' in HTML and "kind:\"num\"" in blocks.get(qid, ""))

# ── ③ 화면이 보낼 수 있는 모든 답을 파이썬에 실제로 넣어 본다 ───────
# 이름을 맞춰 보는 대신 **돌려 본다.** 보기 글자가 하나라도 어긋나면
# `InputError` 가 난다 — 그게 이 검산이 잡으려는 것이다. `NotEligibleError` 는
# 정상이다 (당뇨 진단 "있다" 처럼 일부러 막는 답이 있다).
밑 = dict(age=52, sex="남", height_cm=172.0, weight_kg=78.0, dm_dx="없다",
          dm_family="없다", smoked_ever="있다", smoking_now="매일",
          htn_dx="있다", htn_med="복용", dyslip_dx="있다", dyslip_med="복용",
          drink_freq="주2-3회", binge_freq="월1회", pregnant="아니오")

보낸수 = 0
for qid, table in VOCAB.items():
    for 보기 in re.findall(r'\["[^"]*","([^"]+)"\]', blocks[qid]):
        보낸수 += 1
        try:
            AI.to_model({**밑, qid: 보기})
        except AI.NotEligibleError:
            pass                                   # 일부러 막는 답
        except AI.InputError as e:
            chk(f"{qid} = {보기} 를 파이썬이 받는다", False, str(e))
        except Exception as e:                     # noqa: BLE001
            chk(f"{qid} = {보기} 에서 뜻밖의 오류", False, f"{type(e).__name__}: {e}")
chk(f"화면의 보기 {보낸수}개를 파이썬이 모두 받는다", True)

# 화면이 묻지 않는 칸이 파이썬에 남아 있지 않은지 — 이름을 빼먹으면 NaN 이 된다
chk("화면의 질문 id 가 모델 입력을 다 채운다",
    len(AI.to_model(밑).columns) == 11, "11개가 아니다")
chk("건너뛰기가 걸린 판도 통과한다",
    AI.to_model({**밑, "smoked_ever": "없다", "smoking_now": None,
                 "htn_dx": "없다", "htn_med": None,
                 "dyslip_dx": "없다", "dyslip_med": None,
                 "drink_freq": "전혀", "binge_freq": None}).shape == (1, 11))

# ── ③-2 건너뛰기마다 보내는 것이 파이썬에 맞는지 ────────────────────
# **칸을 빼는 것과 값을 보내는 것은 다르다.** 화면이 질문을 건너뛰어도 파이썬이
# 그 칸을 읽는 경우가 있고, 그때 빼면 400 이 난다. 처음 판이 바로 그랬다 —
# 흡연 경험 "모른다" 는 ⑬을 건너뛰는데 파이썬은 "없다" 일 때만 건너뛴다.
남 = {k: v for k, v in 밑.items() if k != "pregnant"}
건너뛰기 = [
    ("성별 남 → 임신 안 물음", 남, None),
    ("흡연 없다 → 현재흡연 빼기",
     {**남, "smoked_ever": "없다"} | {"smoking_now": None}, None),
    ("흡연 모름 → 현재흡연 '모른다' 보내기",
     {**남, "smoked_ever": "모른다", "smoking_now": "모른다"}, None),
    ("고혈압 없다 → 혈압약 빼기", {**남, "htn_dx": "없다", "htn_med": None}, None),
    ("고지혈 없다 → 약 빼기", {**남, "dyslip_dx": "없다", "dyslip_med": None}, None),
    ("음주 전혀 → 폭음 빼기", {**남, "drink_freq": "전혀", "binge_freq": None}, None),
    ("음주 모름 → 폭음은 묻는다", {**남, "drink_freq": "모른다"}, None),
]
for 이름, 몸, _ in 건너뛰기:
    몸 = {k: v for k, v in 몸.items() if v is not None}
    try:
        AI.to_model(몸)
        chk(이름, True)
    except Exception as e:                                     # noqa: BLE001
        chk(이름, False, f"{type(e).__name__}: {e}")

# 화면이 값을 채워 넣지 않으면 정말 막히는지 — payload() 가 있어야 하는 이유
try:
    AI.to_model({k: v for k, v in {**남, "smoked_ever": "모른다"}.items()
                 if k != "smoking_now"})
    chk("흡연 모름에서 칸을 빼면 파이썬이 막는다", False, "안 막혔다 — payload() 가 필요 없어졌나")
except AI.InputError:
    chk("흡연 모름에서 칸을 빼면 파이썬이 막는다", True)
chk("화면이 흡연 모름에 값을 채워 넣는다",
    'A.smoked_ever === "모른다") p.smoking_now = "모른다"' in HTML)

# ── ③-3 막힌 화면은 고칠 칸을 내놓는다 ──────────────────────────────
for 관문, 칸 in [("나이", '"age"'), ("체질량지수", '"height_cm","weight_kg"')]:
    chk(f"{관문} 관문이 고칠 칸을 내놓는다", f"fix:[{칸}]" in HTML.replace(", ", ","))

# ── ④ 결과 화면: 비교 문장은 없고, 눌러서 묻는 것이 서버와 맞는지 ──────
# 같은 나이·성별 **전체**의 관측 양성률을 옆에 놓던 줄을 뺐다. 위험요인이
# 많은 사람이 "28.4%, 평균 25.2%" 를 보고 안심해서다. 되살아나면 알아야 한다.
# 찾는 것은 **코드**다. 주석에 적힌 이름까지 걸리면 "지웠다" 고 적은 글이
# 검산을 깨뜨린다 — 실제로 한 번 깨뜨렸다.
for 흔적, 뭐 in [("const BASE", "기준선 표"), ("const bandName", "나이 칸 이름"),
                 ('class="base"', "비교 문단"), (".base{", "비교 문단 CSS")]:
    chk(f"{뭐}가 되살아나지 않았다", 흔적 not in HTML,
        "비교를 되살리려면 archive/진행상황_2026-12-12.md 18절을 먼저 읽어라")

chk("사람 수를 소수점으로 세지 않는다", "Math.round(c.probability * 100)" in HTML,
    '"약 28.4명" 이 아니라 "약 28명"')

# ── ⑤ 카드 셋 — 등록표와 화면 글자가 맞는지 ──────────────────────────
# 글자는 화면이 가지고 서버는 코드만 보낸다(계약 4절). 그래서 **등록된 카드마다
# 화면에 글이 있는지**는 여기서만 확인할 수 있다. 없으면 제목과 숫자만 뜬다.
카드글 = HTML.split("const CARD_TEXT = {")[1].split("\n};")[0]
for c in AI.CARDS:
    chk(f"{c['id']} 카드의 글이 화면에 있다", re.search(rf"^  {c['id']}:", 카드글, re.M))
    chk(f"  {c['id']} 라벨이 등록표와 같다", f'"{c["라벨"]}"' in HTML or c["라벨"] in HTML,
        "서버가 보낸 label 을 쓰므로 글자가 화면에 또 있을 필요는 없다")

# 방향은 **숫자 앞**에 온다. 괄호로 뒤에 붙이면 덧붙인 말처럼 읽혀 눈이
# 숫자에서 멈춘다 — HDL 단독 양성 409명이 정반대로 읽는다 (계약 12절 ㉤).
chk("기준 표가 방향을 숫자 앞에 찍는다", "<b>${direction}</b> · ${value}" in HTML)
# 값까지 통째로 견준다. 방향이 뒤집히거나 숫자가 바뀌면 사용자가 기준을 거꾸로 읽는다.
기준줄 = re.findall(r'\["([^"]*)", "([^"]*)", "([^"]*)"\]', 카드글)
chk("기준 일곱 줄의 항목·방향·값이 맞다", 기준줄 == [
    ("공복혈당", "높음", "110mg/dL 이상"), ("당화혈색소", "높음", "6.1% 이상"),
    ("총콜레스테롤", "높음", "240 이상"), ("중성지방", "높음", "200 이상"),
    ("LDL 콜레스테롤", "높음", "160 이상"), ("HDL 콜레스테롤", "낮음", "40 미만"),
    ("혈중 요산", "높음", "7.0mg/dL 이상 (남녀 같은 기준)")], f"{기준줄}")
for 방향 in ("높음", "낮음"):
    chk(f"'{방향}' 줄이 있다", f'"{방향}"' in 카드글)

# 기준 개수를 코드에 적지 않는다 — 표 길이에서 센다 (계약 12절 ㉤).
chk("기준 개수를 표 길이에서 센다", "criteriaPhrase(text.criteria.length)" in HTML)
for 박힌 in ('"두 가지 기준', '"네 가지 기준', "아래 두 가지", "아래 네 가지"):
    chk(f"개수를 문구에 박지 않았다 ({박힌})", 박힌 not in HTML)

# 안내는 서버가 **코드**로 보낸다. 화면의 번역표와 서버 코드가 맞아야 한다.
안내서버 = {AI._notice_lipid({"dm": AI.DM_DX["있다"]})}
안내화면 = set(re.findall(r"^  (\w+):", HTML.split("const NOTICE_TEXT = {")[1]
                        .split("\n};")[0], re.M))
chk("안내 코드가 서버와 같다", 안내화면 == 안내서버, f"화면 {안내화면} · 서버 {안내서버}")

# 70세 이상 여성 요산 카드의 자리를 채웠다 (㉥ ①, 2026-12-20). 서버는 **코드**만
# 보내고 글자는 화면의 `HIDDEN_TEXT` 가 가진다 — 계약 4절.
숨김서버 = {AI._hide_uric({"sex": AI.SEX["여"], "age": AI.URIC_HIDE_AGE})}
숨김화면 = set(re.findall(r"^  (\w+):", HTML.split("const HIDDEN_TEXT = {")[1]
                        .split("\n};")[0], re.M))
chk("숨김 코드가 서버와 같다", 숨김화면 == 숨김서버, f"화면 {숨김화면} · 서버 {숨김서버}")
chk("서버가 숨김 사유를 글자로 보내지 않는다",
    all(not re.search(r"[가-힣]", c or "") for c in 숨김서버),
    "글자가 서버에 있으면 화면·대본과 세 군데가 된다")
chk("숨긴 카드가 왜 없는지를 쓴다", "HIDDEN_TEXT[hiddenCode]" in HTML,
    "숫자만 빼고 아무 말도 없으면 고장으로 읽힌다")
# 방향("실제보다 낮게")을 밝히는 것이 이 문장의 핵심이다. 낮은 숫자가 거짓
# 안심으로 읽히는 것이 2026-12-12 의 실패였다.
chk("그 문장이 방향을 밝힌다", "실제보다 낮게" in HTML,
    "낮게 본다는 것을 빼면 거짓 안심이 남는다")

# 눌러서 묻는 것 — 왼쪽 값이 서버로 간다. 서버 목록과 **같아야** 한다.
물음화면 = re.findall(r'^\s*\["([^"]+)",\s*"', HTML.split("const QA = [")[1].split("\n];")[0],
                     re.M)
sys.path.insert(0, str(ROOT))
from api.index import RESULT_QUESTIONS as 물음서버                        # noqa: E402

chk("눌러서 묻는 것이 셋이다", len(물음화면) == 3, f"{물음화면}")
chk("화면의 물음 값이 서버 허용 목록과 같다", 물음화면 == list(물음서버),
    f"화면 {물음화면} · 서버 {list(물음서버)}")
chk("물음 답을 미리 그려 두고 숨긴다", 'id="qa-opts"' in HTML and "hidden" in HTML,
    "누를 때마다 innerHTML 에 글을 넣지 않는다")

# ── ⑥ 링크 미리보기 — 카톡·슬랙이 읽는 것 ────────────────────────────
# 여기가 어긋나면 **조용히** 빈 카드가 뜬다. 앱은 멀쩡히 돌아가고 아무 오류도
# 안 나므로, 링크를 붙여 보기 전에는 모른다. 그래서 검산으로 묶는다.
print("\n[링크 미리보기]")
og = dict(re.findall(r'<meta property="(og:[^"]+)" content="([^"]*)">', HTML))
for k in ("og:type", "og:url", "og:title", "og:description", "og:image"):
    chk(f"{k} 가 있다", bool(og.get(k)), f"({og.get(k, '')[:46]})")

그림 = og.get("og:image", "")
chk("그림 주소가 절대 주소다", 그림.startswith("https://"),
    "상대 주소를 쓰면 카톡이 못 찾는다")
chk("주소가 og:url 과 같은 곳을 가리킨다",
    그림.startswith(og.get("og:url", "\0").rstrip("/")), f"({그림})")

그림파일 = ROOT / "public" / 그림.rsplit("/", 1)[-1]
chk("그 그림 파일이 실제로 있다", 그림파일.exists(), f"(public/{그림파일.name})")
if 그림파일.exists():
    from struct import unpack
    w, h = unpack(">II", 그림파일.read_bytes()[16:24])      # PNG 의 IHDR
    적은크기 = dict(re.findall(
        r'<meta property="og:image:(width|height)" content="([^"]*)">', HTML))
    chk("적어 둔 크기가 실제 크기와 같다",
        (적은크기.get("width"), 적은크기.get("height")) == (str(w), str(h)),
        f"(실제 {w}×{h} · 적어 둔 것 {적은크기.get('width')}×{적은크기.get('height')})")
    chk("카카오가 권하는 800×400 이상이다", w >= 800 and h >= 400, f"({w}×{h})")

# 카드 이름이 **등록표와 같아야 한다** — 다르면 열었을 때 딴 것이 뜬다.
alt = og.get("og:image:alt", "")
빠진것 = [c["라벨"] for c in AI.CARDS if c["라벨"] not in alt]
chk("미리보기 설명에 카드 셋이 다 있다", not 빠진것,
    f"(빠짐 {빠진것})" if 빠진것 else f"({alt})")

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

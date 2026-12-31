/* 화면의 자바스크립트를 **실제 index.html 에서 꺼내** 돌린다.
   브라우저 없이 돌리려고 DOM 을 최소한만 흉내 낸다. 보는 것은 하나다 —
   "ev() 가 맞는 때에, 맞는 이름으로 나가나".

   이 시험이 있는 이유: 지난번 실제 버그가 **화면이 서버가 요구하는 칸을
   빼고 보낸** 것이었다. 이름 목록을 맞대는 것(check_event.py)으로는
   "언제 보내나" 를 못 본다.                     node checks/flow.js         */
const fs = require("fs"), path = require("path");
const HTML = fs.readFileSync(path.join(__dirname, "..", "public", "index.html"), "utf8");

let ok = 0, bad = 0;
const chk = (label, cond, note = "") => {
  cond ? ok++ : bad++;
  console.log(`  ${cond ? "✅" : "❌"} ${label} ${note}`);
};

// ── DOM 흉내. draw() 가 멈추지 않을 만큼만 ──────────────────────────────
const el = () => ({ innerHTML: "", textContent: "", value: "", disabled: false,
                    style: {}, scrollTop: 0, scrollHeight: 0,
                    querySelectorAll: () => [], querySelector: () => null,
                    focus: () => {}, onclick: null, onkeydown: null });
const elements = {};
const visibilityHandlers = [];
globalThis.document = {
  getElementById: id => (elements[id] = elements[id] || el()),
  querySelectorAll: () => [],
  querySelector: () => el(),
  addEventListener: (t, f) => { if (t === "visibilitychange") visibilityHandlers.push(f); },
  visibilityState: "visible",
  body: el(),
};
globalThis.window = globalThis;
globalThis.scrollTo = () => {};
Object.defineProperty(globalThis, "crypto", {         // node 23 은 getter 전용
  value: { randomUUID: () => "testsid00000" }, configurable: true });

// setTimeout: 내가 직접 흘린다. 바로 실행하면 뜸 타이머가 꼬인다.
const timers = [];
globalThis.setTimeout = (f) => { timers.push(f); return timers.length; };
globalThis.clearTimeout = (t) => { if (t) timers[t - 1] = null; };
const flushTimers = () => { const q = timers.splice(0); q.forEach(f => f && f()); };

// 보낸 것을 모은다
const sent = [];
globalThis.fetch = (url, opt) => {
  sent.push({ url: url, body: JSON.parse(opt.body), method: "fetch" });
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({}) });
};
Object.defineProperty(globalThis, "navigator", { configurable: true, value: {
  sendBeacon: (url, blob) => {
    sent.push({ url: url, body: JSON.parse(blob.body), method: "beacon" }); return true; } } });
if (typeof navigator.sendBeacon !== "function")      // 넣었는지 **확인한다**
  throw new Error("navigator 흉내가 안 들어갔다 — 시험 자체가 거짓말을 한다");
globalThis.Blob = class { constructor(parts) { this.body = parts[0]; } };
globalThis.AbortController = class { constructor() { this.signal = {}; } abort() {} };

// ── 화면 코드를 꺼내 돌린다 ─────────────────────────────────────────────
const code = HTML.split("<script>")[1].split("</script>")[0];
const exportNames = ["put", "edit", "gate", "A", "nextQ", "answered", "Q", "SID", "result",
                "QA", "askedQuestions"];
eval(code + `\n;globalThis.exported = {${exportNames.join(",")}};`);
const { put, edit, A, nextQ, Q, QA, askedQuestions } = globalThis.exported;

/* 눌러서 묻는 버튼을 흉내 낸다. 기본 stub 은 querySelectorAll 이 빈 배열이라
   bind() 가 버튼을 못 찾고, 그러면 **누르는 길이 시험에 없다.** 같은 배열을
   계속 돌려주므로 bind() 가 onclick 을 여기에 꽂아 준다. */
const fakeButtons = QA.map(([id]) => ({ dataset: { ask: id }, hidden: false, onclick: null }));
const intentButtons = ["will_test", "no", "already_planned"].map(v => ({ dataset: { intent: v }, onclick: null }));
const suggestButton = { dataset: {}, onclick: null };
elements["ask"].querySelectorAll = sel => ({ "[data-ask]": fakeButtons, "[data-intent]": intentButtons,
                                             "[data-suggest]": [suggestButton] })[sel] || [];

const events = () => sent.filter(x => x.url === "/api/event").map(x => x.body);
const lastEvent = () => events().slice(-1)[0];

// ── ① 첫 답에서 시작이 나간다 ───────────────────────────────────────────
console.log("[열림 · 시작]");
/* 전에는 "답하기 전에는 아무것도 안 보낸다" 였다. 열림이 생기면서 낡았다.
   **느슨하게 고치지 않는다.** 뜻은 "답을 누르기 전에 답에 관한 건 아무것도
   안 나간다" 였으니, 그 뜻을 그대로 적는다 — 열림 하나만 나가고 나머지는 없다.
   "열림을 빼고 센다" 로 고치면 시작이나 마침이 일찍 나가도 통과한다. */
const firstEvents = events();
chk("답하기 전에 나간 것은 열림 하나뿐이다",
    firstEvents.length === 1 && firstEvents[0].event === "open",
    `(${firstEvents.length}줄: ${firstEvents.map(x => x.event).join(",")})`);
chk("열림에 자리가 없다", firstEvents[0]?.place === undefined, `(${firstEvents[0]?.place})`);
chk("열림이 유입을 싣는다", typeof firstEvents[0]?.referral === "object", `(${JSON.stringify(firstEvents[0]?.referral)})`);
for (const k of Object.keys(firstEvents[0]?.referral || {}))
  chk(`유입의 열쇠 '${k}' 가 q·ref 중 하나다`, k === "q" || k === "ref");

put("age", 52); flushTimers();
chk("첫 답에서 시작이 나간다", lastEvent()?.event === "start", `(${lastEvent()?.event})`);
chk("시작에는 자리가 없다", lastEvent()?.place === undefined);
chk("sid 가 붙어 있다", lastEvent()?.sid === "testsid0000".slice(0, 12) || /^\w+$/.test(lastEvent()?.sid));
const countAfterStart = events().length;
put("dm_dx", "없다"); put("sex", "남"); flushTimers();
chk("두 번째·세 번째 답에서는 시작이 또 안 나간다", events().length === countAfterStart,
    `(${events().length - countAfterStart}줄 늘었다: ${events().slice(countAfterStart).map(x => x.event + "/" + x.place).join(",")})`);

// ── ② 관문에 걸리면 막힘이 나간다 ───────────────────────────────────────
console.log("\n[막힘]");
put("height_cm", 170); put("weight_kg", 20); flushTimers();       // 체질량 6.9
chk("체질량 관문에서 막힘이 나간다", lastEvent()?.event === "blocked", `(${lastEvent()?.event})`);
chk("관문 이름이 'bmi_range' 다", lastEvent()?.place === "bmi_range", `(${lastEvent()?.place})`);
chk("깊이가 답한 칸 수다", lastEvent()?.depth === 5, `(${lastEvent()?.depth})`);

edit("weight_kg");
chk("고치는 것만으로는 아무것도 안 보낸다", lastEvent()?.event === "blocked");
put("weight_kg", 19); flushTimers();                               // 또 막힌다
chk("고쳐서 또 막히면 **또 한 줄** 나간다",
    events().filter(x => x.event === "blocked").length === 2,
    `(막힘 ${events().filter(x => x.event === "blocked").length}줄)`);
chk("고친 횟수가 올라갔다", lastEvent()?.edit_count === 1, `(${lastEvent()?.edit_count})`);

const blockedBefore = events().filter(x => x.event === "blocked").length;
edit("weight_kg"); put("weight_kg", 74); flushTimers();
chk("통과하면 막힘이 안 나간다",
    events().filter(x => x.event === "blocked").length === blockedBefore, `(${blockedBefore}줄 그대로)`);

// ── ③ 떠날 때 ───────────────────────────────────────────────────────────
console.log("\n[떠남]");
document.visibilityState = "hidden";
visibilityHandlers.forEach(f => f());
chk("떠남이 beacon 으로 나간다", sent.slice(-1)[0]?.method === "beacon",
    `(${sent.slice(-1)[0]?.method})`);
chk("그때 보고 있던 칸을 가리킨다", lastEvent()?.place === nextQ().id,
    `(${lastEvent()?.place} / 지금 ${nextQ().id})`);
const countAfterLeave = events().length;
visibilityHandlers.forEach(f => f());
chk("탭을 여러 번 옮겨도 한 줄이다", events().length === countAfterLeave,
    `(${events().length - countAfterLeave}줄 늘었다)`);

// ── ④ 서버 목록과 맞나 ──────────────────────────────────────────────────
// ── ③-2 결과를 보면 마침과 의향이 나간다 ───────────────────────────────
console.log("\n[마침 · 의향]");
document.visibilityState = "visible";
for (const [id, v] of [["dm_family","없다"],["htn_dx","없다"],["dyslip_dx","없다"],
                       ["smoked_ever","없다"],["drink_freq","월1회"],["binge_freq","전혀없음"]]) {
  put(id, v); flushTimers();
}
/* 서버가 주는 모양 그대로 넣는다 — `/api/cards` 의 `cards` 배열(계약 4절).
   확률 하나가 아니라 카드 셋이다. */
const threeCards = [
  {id:"dm",    label:"혈당",      status:"ok", probability:0.137,
   reason:null, notice:null, model:"dm_risk_v1"},
  {id:"lipid", label:"혈중 지질", status:"ok", probability:0.312,
   reason:null, notice:null, model:"lipid_risk_v1"},
  {id:"uric",  label:"요산",      status:"ok", probability:0.188,
   reason:null, notice:null, model:"uric_risk_v1"},
];
globalThis.exported.result(threeCards); flushTimers();
const finishEvents = events().filter(x => x.event === "finish");
chk("결과를 보면 마침이 한 번 나간다", finishEvents.length === 1, `(${finishEvents.length}줄)`);
const t = finishEvents[0]?.dwell_seconds || {};
chk("마침이 머문시간을 싣는다", Object.keys(t).length > 0, `(${Object.keys(t).length}칸)`);
const questionIds = Q.map(q => q.id);
const unknownIds = Object.keys(t).filter(k => !questionIds.includes(k));
chk("머문시간의 열쇠가 전부 질문 id 다", !unknownIds.length,
    unknownIds.length ? `(${unknownIds})` : `(${Object.keys(t).length}칸)`);
const badValues = Object.entries(t).filter(([, v]) => typeof v !== "number" || v < 0 || v > 3600);
chk("머문시간의 값이 전부 0~3600 의 수다", !badValues.length, `(${JSON.stringify(badValues)})`);
chk("마침이 고친칸을 싣는다", Array.isArray(finishEvents[0]?.edited_fields), `(${JSON.stringify(finishEvents[0]?.edited_fields)})`);
chk("고친칸이 20개를 넘지 않는다", (finishEvents[0]?.edited_fields || []).length <= 20);

const intentChoices = ["will_test", "no", "already_planned"];
chk("화면이 의향 보기 셋을 모두 갖고 있다",
    intentChoices.every(v => HTML.includes(`"${v}"`)), `(${intentChoices.filter(v => HTML.includes(`"${v}"`))})`);

intentButtons.forEach(b => b.onclick()); flushTimers();
const intentPlaces = events().filter(x => x.event === "intent").map(x => x.place);
chk("의향을 누르면 고른 값이 나간다", intentPlaces.join() === intentChoices.join(), `(${intentPlaces})`);

// ── ③-3 눌러서 묻기 ───────────────────────────────────────────────────
console.log("\n[물음]");
chk("결과를 보기 전에는 물음이 안 나간다",
    events().filter(x => x.event === "question").length === 0);

const firstButton = fakeButtons[0];
chk("bind() 가 물음 버튼에 onclick 을 꽂았다", typeof firstButton.onclick === "function");
firstButton.onclick(); flushTimers();
const askEvents = events().filter(x => x.event === "question");
chk("누르면 물음이 한 번 나간다", askEvents.length === 1, `(${askEvents.length}줄)`);
chk("물음이 어느 것인지 싣는다", askEvents[0]?.place === QA[0][0], `(${askEvents[0]?.place})`);
chk("누른 버튼은 숨는다", firstButton.hidden === true);
chk("답을 보이게 한다", elements["qa-" + QA[0][0]]?.hidden === false,
    `(${elements["qa-" + QA[0][0]]?.hidden})`);

/* 같은 것을 두 번 눌러도 두 번 안 나간다. 화면에서는 버튼이 숨으니 못 누르지만,
   숨은 버튼을 누를 길(개발자도구·접근성 도구)이 있어서 코드가 막아야 한다. */
firstButton.onclick(); flushTimers();
chk("같은 것을 두 번 눌러도 한 번만 나간다",
    events().filter(x => x.event === "question").length === 1,
    `(${events().filter(x => x.event === "question").length}줄)`);

fakeButtons[1].onclick(); fakeButtons[2].onclick(); flushTimers();
chk("셋을 다 누르면 셋 다 나간다",
    events().filter(x => x.event === "question").length === 3);
chk("셋을 다 누르면 버튼 묶음이 숨는다", elements["qa-opts"]?.hidden === true,
    `(${elements["qa-opts"]?.hidden})`);
chk("물음 목록이 누른 것 셋뿐이다", askedQuestions.length === 3 && askedQuestions.every(id => QA.some(q => q[0] === id)),
    `(${askedQuestions})`);

console.log("\n[보낸 이름이 서버 목록 안에 있나]");
const fieldIds = Q.map(q => q.id);
const gateNames = ["age_range", "currently_pregnant", "pregnancy_unknown", "bmi_range"];
const violations = events().filter(x =>
  x.event === "blocked" ? !gateNames.includes(x.place)
  : x.event === "leave" ? !(fieldIds.includes(x.place) || ["blocked", "review", "result"].includes(x.place))
  : x.event === "intent" ? !["will_test", "no", "already_planned"].includes(x.place)
  : x.event === "question" ? !QA.some(q => q[0] === x.place)
  : x.place !== undefined);          // 시작·열림·마침은 자리가 없어야 한다
chk("보낸 줄 전부가 서버 목록 안이다", violations.length === 0,
    violations.length ? `(${JSON.stringify(violations[0])})` : `(${events().length}줄)`);
chk("사람이 적은 값은 한 줄에도 없다",
    !JSON.stringify(events()).match(/170|74|52|19/g)?.some(v => v !== "19"),
    "(나이·키·몸무게가 안 나간다)");

/* ── ⑤ 카드가 실제로 그려지나 ──────────────────────────────────────────
   check_screen.py 는 **글자가 있는지**를 본다. 여기서는 `result()` 에 서버
   모양을 넣고 **나온 HTML** 을 본다. 그 둘은 다른 것을 잡는다 — 글은 있는데
   카드 하나만 그리거나, 지질 카드에 당뇨 설명이 붙는 것은 여기서만 걸린다. */
console.log("\n[카드가 그려지나]");
const drawnHtml = () => elements["ask"].innerHTML;
const countOf = (s, piece) => s.split(piece).length - 1;

globalThis.exported.result(threeCards); flushTimers();
let h = drawnHtml();
chk("카드 셋이 다 그려진다", countOf(h, 'class="out"') === 3, `(${countOf(h, 'class="out"')}장)`);
chk("순서가 등록 순서다",
    h.indexOf("혈당") < h.indexOf("혈중 지질") && h.indexOf("혈중 지질") < h.indexOf("요산"),
    "확률 크기로 정렬하지 않는다");
chk("확률 셋이 다 찍힌다",
    ["13.7", "31.2", "18.8"].every(p => h.includes(p + "<i>%</i>")));
chk("기준 표가 카드마다 있다", countOf(h, 'class="crit"') === 3, `(${countOf(h, 'class="crit"')}개)`);
chk("기준 줄이 2+4+1 = 7 이다", countOf(h, "<tr><td>") === 7, `(${countOf(h, "<tr><td>")}줄)`);
chk("지질 단위가 칸 제목에 있다", h.includes("해당 기준 (mg/dL)"));
chk("HDL 방향이 낮음이다", h.includes("<b>낮음</b> · 40 미만"));
chk("개수에 맞춰 문장이 갈린다",
    h.includes("두 가지 기준 중 하나 이상") && h.includes("네 가지 기준 중 하나 이상")
    && h.includes("아래 기준에 해당"), "2개·4개·1개");
chk("요산 카드에 '어떤 항목인지' 를 안 쓴다",
    countOf(h, "어떤 항목이 기준에 해당하는지는") === 2, "기준이 하나뿐이라 당연한 말이 된다");
/* 카드 **상자 안만** 본다. 눌러서 묻는 셋은 혈당 전용이라 당화혈색소가 거기도
   나오는데, 그걸 같이 세면 "지질 카드에 당뇨 설명이 붙었나" 를 못 가른다. */
const boxes = h.split('<div class="out').slice(1).map(s => s.split("</div>")[0]);
chk("카드 상자가 셋으로 갈린다", boxes.length === 3, `(${boxes.length}개)`);
for (const [i, forbidden] of [[1, "당화혈색소"], [2, "당화혈색소"],
                         [1, "대한당뇨병학회"], [2, "대한당뇨병학회"],
                         [0, "콜레스테롤"], [2, "콜레스테롤"],
                         [0, "요산"], [1, "요산"]])
  chk(`${["혈당", "지질", "요산"][i]} 카드에 '${forbidden}' 가 없다`,
      !boxes[i].includes(forbidden), "결과 렌더러를 그대로 재사용하면 섞인다");
chk("출처가 카드마다 있다", countOf(h, 'class="src"') === 3, `(${countOf(h, 'class="src"')}개`);
/* 출처는 **기준 표 바로 아래**다. 한계 뒤에 두면 "진단이 아니에요 — 질병관리청"
   으로 읽혀 출처가 한계의 근거처럼 보인다. 덧붙임(6.5%)은 그 사이에 온다 —
   같은 합의문에 나오는 숫자라 출처 뒤로 가면 근거가 끊긴 것처럼 보인다. */
chk("차례가 표 → 덧붙임 → 출처 → 한계 다",
    h.indexOf("6.1% 이상") < h.indexOf("6.5% 이상")
    && h.indexOf("6.5% 이상") < h.indexOf("2025 대한당뇨병학회")
    && h.indexOf("2025 대한당뇨병학회") < h.indexOf("이 결과는 진단이 아니에요"));
chk("덧붙임은 혈당 카드에만 있다", countOf(h, 'class="also"') === 1, `(${countOf(h, 'class="also"')}개)`);

// 막힌 카드 — 혈당이 진단으로 막히고 지질에 안내가 붙는다
globalThis.exported.result([
  {id:"dm", label:"혈당", status:"ineligible", probability:null,
   reason:"이미 당뇨병 진단을 받으신 분께는 혈당 결과를 보여드릴 수 없어요.", notice:null},
  {id:"lipid", label:"혈중 지질", status:"ok", probability:0.4,
   reason:null, notice:"dm_annual_lipid"},
  {id:"uric", label:"요산", status:"ok", probability:0.2, reason:null, notice:null},
]); flushTimers();
h = drawnHtml();
chk("막힌 카드는 점선 상자다", h.includes('class="out off"'));
chk("막힌 카드에 숫자가 없다", countOf(h, 'class="pct"') === 2, `(${countOf(h, 'class="pct"')}개)`);
chk("막힌 카드에 기준 표를 안 붙인다", countOf(h, 'class="crit"') === 2);
chk("왜 막혔는지 서버 사유를 그대로 보인다", h.includes("이미 당뇨병 진단을"));
chk("되묻지 않는다 — 고치기 버튼이 없다", !h.includes('data-edit="dm_dx"'));
chk("무엇만 보여주는지 목록으로 알린다",
    h.includes("혈당 결과는 보여드릴 수 없어서, 혈중 지질 · 요산 결과만"),
    "질병 이름을 문구에 박지 않는다");
chk("안내가 지질 카드에 붙는다", h.includes("해마다 지질검사를 받기를 권고"));
chk("혈당이 막히면 눌러서 묻기를 숨긴다", !h.includes('id="qa-opts"'),
    "110mg/dL·6.1% 설명이라 받지도 않은 숫자를 설명하게 된다");

// 70세 이상 여성 요산 — 숫자 자리에 **왜 없는지**를 쓴다 (㉥ ①, 2026-12-20)
globalThis.exported.result([
  {id:"dm", label:"혈당", status:"ok", probability:0.1, reason:null, notice:null,
   hidden_reason_code:null},
  {id:"lipid", label:"혈중 지질", status:"ok", probability:0.3, reason:null, notice:null,
   hidden_reason_code:null},
  {id:"uric", label:"요산", status:"ok", probability:null, reason:null, notice:null,
   hidden_reason_code:"uric_low_70f"},
]); flushTimers();
h = drawnHtml();
chk("숨긴 카드도 카드는 그려진다", countOf(h, 'class="out"') === 3);
chk("숨긴 카드에 숫자가 없다", countOf(h, 'class="pct"') === 2, `(${countOf(h, 'class="pct"')}개)`);
chk("숨긴 카드에 '약 N명' 문장이 없다", countOf(h, "약 ") === 2, `(${countOf(h, "약 ")}개)`);
chk("숨긴 카드에도 기준 표와 출처는 남는다",
    h.includes("7.0mg/dL 이상") && countOf(h, 'class="src"') === 3);
chk("왜 없는지를 쓴다", h.includes("확률을 알려드리지 않을게요"),
    "숫자만 빼고 아무 말도 없으면 고장으로 읽힌다");
chk("방향을 밝힌다", h.includes("실제보다 낮게"),
    "낮게 본다는 것을 빼면 거짓 안심이 남는다");
chk("가로줄이 글과 표를 가른다", countOf(h, 'class="hr"') === 3, `(${countOf(h, 'class="hr"')}개)`);
chk("숨겨도 막힌 것처럼 보이지 않는다", !h.includes('class="out off"'),
    "적용 대상이 아닌 것과 숫자를 안 보이는 것은 다르다");
// 코드를 모르면 **문장을 지어내지 않는다** — 자리를 비우고 가로줄도 안 긋는다.
globalThis.exported.result([
  {id:"uric", label:"요산", status:"ok", probability:null, reason:null, notice:null,
   hidden_reason_code:"아직_모르는_코드"},
]); flushTimers();
h = drawnHtml();
chk("모르는 숨김 코드에 글을 지어내지 않는다",
    countOf(h, 'class="said"') === 0 && countOf(h, 'class="hr"') === 0 && h.includes("7.0mg/dL"));

// 머리줄이 숨긴 카드를 "보여드릴게요" 쪽에 넣으면 **약속하고 안 지킨다.**
globalThis.exported.result([
  {id:"dm", label:"혈당", status:"ineligible", probability:null,
   reason:"이미 당뇨병 진단을 …", notice:null},
  {id:"lipid", label:"혈중 지질", status:"ok", probability:0.364,
   reason:null, notice:"dm_annual_lipid"},
  {id:"uric", label:"요산", status:"ok", probability:null, reason:null, notice:null},
]); flushTimers();
h = drawnHtml();
chk("머리줄이 숨긴 카드를 보여준다고 하지 않는다",
    h.includes("혈중 지질 결과만 알려드릴게요") && !h.includes("요산 결과만"),
    "숫자가 없는 카드를 약속하면 안 된다");
chk("그래도 요산 카드는 그려진다", countOf(h, 'class="crit"') === 2 && h.includes("7.0mg/dL"));

/* ── 확률이 비었을 때 0.0% 를 찍지 않나 ──────────────────────────────────
   **이 프로젝트의 최악**은 틀린 숫자를 낮은 쪽으로 보여주는 것이다.
   `null * 100` 은 0 이라, 확률이 빈 응답을 숫자 가지로 흘리면 "0.0% · 약 0명"
   이 뜬다. 실제로 `uncomputable`(app_input 3단계) 이 그 구멍으로 샜다 —
   화면이 ineligible·unavailable 만 이름으로 막고 있었기 때문이다.
   그래서 **상태는 흰 목록으로**(ok 만 숫자) 보고, 확률은 **확률로** 본다. */
const showsZeroPercent = c => {
  globalThis.exported.result([c]); flushTimers();
  return /0\.0<i>%<\/i>/.test(drawnHtml());
};
const emptyCard = {label: "요산", status: "ok", probability: null,
             hidden_reason_code: null, reason: null, notice: null};
chk("확률이 비면 0.0% 를 찍지 않는다", !showsZeroPercent({...emptyCard, id: "uric"}));
chk("글 없는 카드도 0.0% 를 찍지 않는다",
    !showsZeroPercent({...emptyCard, id: "_없는카드", label: "비타민D"}));
chk("모르는 상태는 숫자 자리로 흘러들지 않는다",
    !showsZeroPercent({...emptyCard, id: "uric", status: "uncomputable",
              reason: "이 답으로는 계산할 수 없어요"}),
    "상태를 이름으로 대면 서버가 하나 늘릴 때 또 샌다");
chk("모르는 상태는 막힌 것으로 그린다", drawnHtml().includes('class="out off"'));
chk("그래도 정상 카드는 숫자가 뜬다",
    (globalThis.exported.result([{...emptyCard, id: "uric", probability: 0.265}]),
     flushTimers(), drawnHtml().includes("26.5<i>%</i>")));

/* 의견은 **맨 끝에** 보낸다. 보내는 동안 화면이 의견 창이라 앞에 두면 카드 시험을 가린다. */
console.log("\n[의견]");
suggestButton.onclick();
elements["sugt"] = { ...el(), value: "시험 의견" };
elements["sugok"].onclick();
const suggestion = sent.filter(x => x.url === "/api/suggest").map(x => x.body);
chk("보내기를 누르면 의견이 /api/suggest 로 나간다",
    JSON.stringify(suggestion) === JSON.stringify([{ sid: globalThis.exported.SID, text: "시험 의견", place: "result" }]),
    `(${JSON.stringify(suggestion)})`);

// check_event.py 가 이 줄들을 진짜 서버에 그대로 넣어 본다
if (process.env.FLOW_DUMP) console.log("보낸 이벤트 " + JSON.stringify(events()));

/* 테스트 표시. 보낸 이벤트를 찍은 **뒤에** 둔다 — 화면을 새로 띄워 열림이 더 나간다. */
console.log("\n[테스트 표시]");
const stored = {};
const define = (name, value) => Object.defineProperty(globalThis, name, { value, configurable: true });
define("localStorage", { getItem: k => stored[k] ?? null, setItem: (k, v) => { stored[k] = v; },
                         removeItem: k => { delete stored[k]; } });
let address = "";
define("history", { replaceState: (a, b, url) => { address = String(url); } });
const visit = search => {
  address = "https://example.test/" + search;
  define("location", { search, href: address });
  const sid = new Function(code + "\n;return SID;")();
  return { sid, sent: lastEvent().sid, bar: !elements["testbar"].hidden, address };
};
const on = visit("?s=kakao&test=1"), again = visit(""), off = visit("?test=0"), after = visit("");
localStorage.getItem = () => null;              // 저장이 조용히 안 되는 브라우저
const broken = visit("?test=1");
chk("?test=1 이면 test- sid 로 보내고 화면에 알린다",
    on.sid.startsWith("test-") && on.sid.length <= 36 && on.sent === on.sid && on.bar
    && broken.sid.startsWith("test-") && broken.bar, `(${on.sid})`);
chk("주소에서 test 만 지우고, 다시 와도 테스트다",
    on.address === "https://example.test/?s=kakao" && again.sid.startsWith("test-") && again.bar, `(${on.address})`);
chk("?test=0 이면 꺼지고 꺼진 채로 남는다",
    [off, after].every(v => !v.sid.startsWith("test-") && !v.bar), `(${off.sid})`);

console.log(`\n${ok}/${ok + bad} 통과`);
process.exit(bad ? 1 : 0);

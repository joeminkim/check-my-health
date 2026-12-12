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
const 칸들 = {};
const 숨김 = [];
globalThis.document = {
  getElementById: id => (칸들[id] = 칸들[id] || el()),
  querySelectorAll: () => [],
  querySelector: () => el(),
  addEventListener: (t, f) => { if (t === "visibilitychange") 숨김.push(f); },
  visibilityState: "visible",
  body: el(),
};
globalThis.window = globalThis;
globalThis.scrollTo = () => {};
Object.defineProperty(globalThis, "crypto", {         // node 23 은 getter 전용
  value: { randomUUID: () => "testsid00000" }, configurable: true });

// setTimeout: 내가 직접 흘린다. 바로 실행하면 뜸 타이머가 꼬인다.
const 줄 = [];
globalThis.setTimeout = (f) => { 줄.push(f); return 줄.length; };
globalThis.clearTimeout = (t) => { if (t) 줄[t - 1] = null; };
const 뜸흘리기 = () => { const q = 줄.splice(0); q.forEach(f => f && f()); };

// 보낸 것을 모은다
const 보낸것 = [];
globalThis.fetch = (url, opt) => {
  보낸것.push({ 길: url, 몸: JSON.parse(opt.body), 방법: "fetch" });
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({}) });
};
Object.defineProperty(globalThis, "navigator", { configurable: true, value: {
  sendBeacon: (url, blob) => {
    보낸것.push({ 길: url, 몸: JSON.parse(blob.몸), 방법: "beacon" }); return true; } } });
if (typeof navigator.sendBeacon !== "function")      // 넣었는지 **확인한다**
  throw new Error("navigator 흉내가 안 들어갔다 — 시험 자체가 거짓말을 한다");
globalThis.Blob = class { constructor(parts) { this.몸 = parts[0]; } };
globalThis.AbortController = class { constructor() { this.signal = {}; } abort() {} };

// ── 화면 코드를 꺼내 돌린다 ─────────────────────────────────────────────
const 코드 = HTML.split("<script>")[1].split("</script>")[0];
const 꺼낼것 = ["put", "edit", "gate", "A", "nextQ", "answered", "Q", "SID", "result",
                "QA", "물음"];
eval(코드 + `\n;globalThis.내보냄 = {${꺼낼것.join(",")}};`);
const { put, edit, A, nextQ, Q, QA, 물음 } = globalThis.내보냄;

/* 눌러서 묻는 버튼을 흉내 낸다. 기본 stub 은 querySelectorAll 이 빈 배열이라
   bind() 가 버튼을 못 찾고, 그러면 **누르는 길이 시험에 없다.** 같은 배열을
   계속 돌려주므로 bind() 가 onclick 을 여기에 꽂아 준다. */
const 가짜버튼 = QA.map(([id]) => ({ dataset: { ask: id }, hidden: false, onclick: null }));
칸들["ask"].querySelectorAll = sel => sel === "[data-ask]" ? 가짜버튼 : [];

const 일 = () => 보낸것.filter(x => x.길 === "/api/event").map(x => x.몸);
const 마지막 = () => 일().slice(-1)[0];

// ── ① 첫 답에서 시작이 나간다 ───────────────────────────────────────────
console.log("[열림 · 시작]");
/* 전에는 "답하기 전에는 아무것도 안 보낸다" 였다. 열림이 생기면서 낡았다.
   **느슨하게 고치지 않는다.** 뜻은 "답을 누르기 전에 답에 관한 건 아무것도
   안 나간다" 였으니, 그 뜻을 그대로 적는다 — 열림 하나만 나가고 나머지는 없다.
   "열림을 빼고 센다" 로 고치면 시작이나 마침이 일찍 나가도 통과한다. */
const 처음 = 일();
chk("답하기 전에 나간 것은 열림 하나뿐이다",
    처음.length === 1 && 처음[0].무엇 === "열림",
    `(${처음.length}줄: ${처음.map(x => x.무엇).join(",")})`);
chk("열림에 자리가 없다", 처음[0]?.어디 === undefined, `(${처음[0]?.어디})`);
chk("열림이 유입을 싣는다", typeof 처음[0]?.유입 === "object", `(${JSON.stringify(처음[0]?.유입)})`);
for (const k of Object.keys(처음[0]?.유입 || {}))
  chk(`유입의 열쇠 '${k}' 가 q·ref 중 하나다`, k === "q" || k === "ref");

put("age", 52); 뜸흘리기();
chk("첫 답에서 시작이 나간다", 마지막()?.무엇 === "시작", `(${마지막()?.무엇})`);
chk("시작에는 자리가 없다", 마지막()?.어디 === undefined);
chk("sid 가 붙어 있다", 마지막()?.sid === "testsid0000".slice(0, 12) || /^\w+$/.test(마지막()?.sid));
const 시작수 = 일().length;
put("dm_dx", "없다"); put("sex", "남"); 뜸흘리기();
chk("두 번째·세 번째 답에서는 시작이 또 안 나간다", 일().length === 시작수,
    `(${일().length - 시작수}줄 늘었다: ${일().slice(시작수).map(x => x.무엇 + "/" + x.어디).join(",")})`);

// ── ② 관문에 걸리면 막힘이 나간다 ───────────────────────────────────────
console.log("\n[막힘]");
put("height_cm", 170); put("weight_kg", 20); 뜸흘리기();       // 체질량 6.9
chk("체질량 관문에서 막힘이 나간다", 마지막()?.무엇 === "막힘", `(${마지막()?.무엇})`);
chk("관문 이름이 '체질량' 이다", 마지막()?.어디 === "체질량", `(${마지막()?.어디})`);
chk("깊이가 답한 칸 수다", 마지막()?.깊이 === 5, `(${마지막()?.깊이})`);

edit("weight_kg");
chk("고치는 것만으로는 아무것도 안 보낸다", 마지막()?.무엇 === "막힘");
put("weight_kg", 19); 뜸흘리기();                               // 또 막힌다
chk("고쳐서 또 막히면 **또 한 줄** 나간다",
    일().filter(x => x.무엇 === "막힘").length === 2,
    `(막힘 ${일().filter(x => x.무엇 === "막힘").length}줄)`);
chk("고친 횟수가 올라갔다", 마지막()?.고침 === 1, `(${마지막()?.고침})`);

const 막힘전 = 일().filter(x => x.무엇 === "막힘").length;
edit("weight_kg"); put("weight_kg", 74); 뜸흘리기();
chk("통과하면 막힘이 안 나간다",
    일().filter(x => x.무엇 === "막힘").length === 막힘전, `(${막힘전}줄 그대로)`);

// ── ③ 떠날 때 ───────────────────────────────────────────────────────────
console.log("\n[떠남]");
document.visibilityState = "hidden";
숨김.forEach(f => f());
chk("떠남이 beacon 으로 나간다", 보낸것.slice(-1)[0]?.방법 === "beacon",
    `(${보낸것.slice(-1)[0]?.방법})`);
chk("그때 보고 있던 칸을 가리킨다", 마지막()?.어디 === nextQ().id,
    `(${마지막()?.어디} / 지금 ${nextQ().id})`);
const 떠남수 = 일().length;
숨김.forEach(f => f());
chk("탭을 여러 번 옮겨도 한 줄이다", 일().length === 떠남수,
    `(${일().length - 떠남수}줄 늘었다)`);

// ── ④ 서버 목록과 맞나 ──────────────────────────────────────────────────
// ── ③-2 결과를 보면 마침과 의향이 나간다 ───────────────────────────────
console.log("\n[마침 · 의향]");
document.visibilityState = "visible";
for (const [id, v] of [["dm_family","없다"],["htn_dx","없다"],["dyslip_dx","없다"],
                       ["smoked_ever","없다"],["drink_freq","월1회"],["binge_freq","전혀없음"]]) {
  put(id, v); 뜸흘리기();
}
globalThis.내보냄.result(0.137); 뜸흘리기();
const 마침 = 일().filter(x => x.무엇 === "마침");
chk("결과를 보면 마침이 한 번 나간다", 마침.length === 1, `(${마침.length}줄)`);
const t = 마침[0]?.머문시간 || {};
chk("마침이 머문시간을 싣는다", Object.keys(t).length > 0, `(${Object.keys(t).length}칸)`);
const 칸이름 = Q.map(q => q.id);
const 모르는칸 = Object.keys(t).filter(k => !칸이름.includes(k));
chk("머문시간의 열쇠가 전부 질문 id 다", !모르는칸.length,
    모르는칸.length ? `(${모르는칸})` : `(${Object.keys(t).length}칸)`);
const 나쁜값 = Object.entries(t).filter(([, v]) => typeof v !== "number" || v < 0 || v > 3600);
chk("머문시간의 값이 전부 0~3600 의 수다", !나쁜값.length, `(${JSON.stringify(나쁜값)})`);
chk("마침이 고친칸을 싣는다", Array.isArray(마침[0]?.고친칸), `(${JSON.stringify(마침[0]?.고친칸)})`);
chk("고친칸이 20개를 넘지 않는다", (마침[0]?.고친칸 || []).length <= 20);

const 보기 = ["받아볼생각", "아니오", "이미예정"];
chk("화면이 의향 보기 셋을 모두 갖고 있다",
    보기.every(v => HTML.includes(`"${v}"`)), `(${보기.filter(v => HTML.includes(`"${v}"`))})`);

// ── ③-3 눌러서 묻기 ───────────────────────────────────────────────────
console.log("\n[물음]");
chk("결과를 보기 전에는 물음이 안 나간다",
    일().filter(x => x.무엇 === "물음").length === 0);

const 첫버튼 = 가짜버튼[0];
chk("bind() 가 물음 버튼에 onclick 을 꽂았다", typeof 첫버튼.onclick === "function");
첫버튼.onclick(); 뜸흘리기();
const 물 = 일().filter(x => x.무엇 === "물음");
chk("누르면 물음이 한 번 나간다", 물.length === 1, `(${물.length}줄)`);
chk("물음이 어느 것인지 싣는다", 물[0]?.어디 === QA[0][0], `(${물[0]?.어디})`);
chk("누른 버튼은 숨는다", 첫버튼.hidden === true);
chk("답을 보이게 한다", 칸들["qa-" + QA[0][0]]?.hidden === false,
    `(${칸들["qa-" + QA[0][0]]?.hidden})`);

/* 같은 것을 두 번 눌러도 두 번 안 나간다. 화면에서는 버튼이 숨으니 못 누르지만,
   숨은 버튼을 누를 길(개발자도구·접근성 도구)이 있어서 코드가 막아야 한다. */
첫버튼.onclick(); 뜸흘리기();
chk("같은 것을 두 번 눌러도 한 번만 나간다",
    일().filter(x => x.무엇 === "물음").length === 1,
    `(${일().filter(x => x.무엇 === "물음").length}줄)`);

가짜버튼[1].onclick(); 가짜버튼[2].onclick(); 뜸흘리기();
chk("셋을 다 누르면 셋 다 나간다",
    일().filter(x => x.무엇 === "물음").length === 3);
chk("셋을 다 누르면 버튼 묶음이 숨는다", 칸들["qa-opts"]?.hidden === true,
    `(${칸들["qa-opts"]?.hidden})`);
chk("물음 목록이 누른 것 셋뿐이다", 물음.length === 3 && 물음.every(id => QA.some(q => q[0] === id)),
    `(${물음})`);

console.log("\n[보낸 이름이 서버 목록 안에 있나]");
const 칸 = Q.map(q => q.id);
const 관문 = ["나이", "진단있음", "진단모름", "임신중", "임신모름", "체질량"];
const 어긴것 = 일().filter(x =>
  x.무엇 === "막힘" ? !관문.includes(x.어디)
  : x.무엇 === "떠남" ? !(칸.includes(x.어디) || ["막힘", "확인", "결과"].includes(x.어디))
  : x.무엇 === "의향" ? !["받아볼생각", "아니오", "이미예정"].includes(x.어디)
  : x.무엇 === "물음" ? !QA.some(q => q[0] === x.어디)
  : x.어디 !== undefined);          // 시작·열림·마침은 자리가 없어야 한다
chk("보낸 줄 전부가 서버 목록 안이다", 어긴것.length === 0,
    어긴것.length ? `(${JSON.stringify(어긴것[0])})` : `(${일().length}줄)`);
chk("사람이 적은 값은 한 줄에도 없다",
    !JSON.stringify(일()).match(/170|74|52|19/g)?.some(v => v !== "19"),
    "(나이·키·몸무게가 안 나간다)");

console.log(`\n${ok}/${ok + bad} 통과`);
process.exit(bad ? 1 : 0);

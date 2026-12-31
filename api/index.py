"""건강검진 예측 API — 설문 카드 셋(혈당·혈중 지질·요산)과 결과지 예측 셋.

**sklearn 을 쓰지 않는다.** 예측은 `models/*.onnx` 와 `onnxruntime` 으로만
한다. sklearn 경로는 scipy 까지 270 MB, ONNX 경로는 197 MB 다 — 둘 다 Vercel 의
Python 상한 500 MB 안에 들지만, **덜 가져가면 cold start 가 짧고 버전에 묶이지
않는다** (D-056). 그래서 이 파일은 `prep/model.py` 에서
`prepare`·`onnx_predict`·`load_meta`·`verify_probabilities` 만 가져온다.

**원자료를 읽는 코드에 닿지 않는다.** `prep/data.py` 는 import 하지 않으며,
`prep/model.py` 안에서도 함수 안에서만 import 된다. `checks/check_api.py` 가
실제로 안 올라왔는지 확인한다.

**입력을 실행 로그에 남기지 않는다.** 로그에는 메서드·경로·상태 코드·걸린 시간만 찍는다
(저장에 실패하면 세션 ID 도 찍는다).
**설문의 답·결과·접속 정보는 저장소에 남긴다** (`prep/store.py`). 결과지 화면의
사진과 수치는 저장하지 않는다. 사진은 읽으려고 Google Gemini 로 보낸다.

    uvicorn api.index:app --reload         로컬 실행
    python3 checks/check_api.py            검산
    python3 checks/check_deploy.py         배포 번들만으로 도는지 (빌드 때 돌린다)

파일 이름이 `index.py` 인 이유 — Vercel 의 FastAPI 프리셋이 `api/index.py` 의
`app` 을 진입점으로 자동 인식한다. 다른 파일에서 `app` 을 재수출만 하면
`FASTAPI_ENTRYPOINT_NOT_FOUND` 가 난다는 보고가 있어, 재수출 대신 이름을 옮겼다.
`vercel.json` 의 catch-all rewrite 는 쓰지 않는다 — `/(.*)` → `/api/index` 를
걸면 FastAPI 가 모든 요청에서 `/api/index` 를 받아 **실제 라우트가 전부 404** 가
된다는 보고가 여럿 있다 (D-059).
"""
from __future__ import annotations

import itertools
import json
import logging
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.error import HTTPError

import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prep"))

import photo_input
import photo_extract
import app_input as A                                       # noqa: E402
import model as M                                           # noqa: E402
import store as S                                           # noqa: E402

ONNX = ROOT / "models" / "dm_risk_v1.onnx"
TOL = 1e-6                      # ONNX 는 float32 로 계산한다

log = logging.getLogger("dm_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

# 준비 상태. 검산을 통과하기 전에는 확률을 돌려주지 않는다.
STATE: dict = {"ready": False, "why": "아직 시작하지 않았다", "meta": None, "load_ms": None}


# 카드별 준비 상태. **한 모델이 죽어도 나머지 카드는 돈다** — 계약 4절.
MODELS: dict = {}         # 카드 id → {"ok", "why", "meta", "onnx", "ms"}


def _load_and_verify(model_name: str) -> dict:
    """모델 하나를 올리고 **검산한다.** 통과하기 전에는 준비 완료라고 하지 않는다.

    검사하는 것은 "정해진 입력 여섯 줄에서 저장 당시와 같은 확률이 나오는가" 다.
    원자료가 없어도 되도록 합성 입력을 쓴다 — 검산용 여섯 줄은 보기 목록에서
    만든 것이고 실제 사람이 아니다 (D-051).
    """
    t0 = time.perf_counter()
    onnx = ROOT / "models" / f"{model_name}.onnx"
    def _load_result(**kw):
        return {"onnx": onnx, "ms": round((time.perf_counter() - t0) * 1000, 1), **kw}
    try:
        meta = M.load_meta(model_name)
        if not onnx.exists():
            raise FileNotFoundError(f"{onnx.name} 이 없다")
        for k in ("입력", "검산용 입력", "검산용 기대 확률"):
            if k not in meta:
                raise ValueError(f"메타데이터에 '{k}' 가 없다 — 검산할 수 없다")
        cols = meta["입력"]
        rows = meta["검산용 입력"]
        n = len(M.check_rows(cols))           # 몇 줄이어야 하는지는 코드가 정한다
        if len(rows) != n:
            raise ValueError(f"검산용 입력이 {len(rows)}줄이다 — {n}줄이어야 한다")
        # **`load()` 와 같은 함수를 쓴다.** 전에는 비슷한 코드를 베껴 썼고,
        # 베낀 쪽의 결함(NaN 이면 통과)까지 함께 옮겨졌다 — D-057.
        off = M.verify_probabilities(
            M.onnx_predict(onnx, pd.DataFrame(rows), cols),
            meta["검산용 기대 확률"], n, TOL, f"{model_name} 시작 검산")
        return _load_result(ok=True, why=None, meta=meta, off=off)
    except Exception as e:                                   # noqa: BLE001
        return _load_result(ok=False, why=f"{type(e).__name__}: {e}", meta=None, off=None)


def _warm() -> None:
    """등록된 카드를 돌며 검산한다. **개수를 여기 적지 않는다** — 계약 1절.

    `STATE` 는 **당뇨 하나의 상태**로 남긴다. 옛 경로(`/api/predict`)가 그것을
    보고 503 을 내기 때문이다. 당뇨가 죽고 지질이 살아 있으면 옛 경로는 503,
    새 경로(`/api/cards`)는 200 에 지질 카드만 담아 돌려준다.
    """
    for c in A.CARDS:
        MODELS[c["id"]] = r = _load_and_verify(c["onnx"])
        if r["ok"]:
            log.info("%s 준비 완료 %sms · 검산 최대 차이 %.2e", c["id"], r["ms"], r["off"])
        else:
            log.error("%s 준비 실패 %sms · %s", c["id"], r["ms"], r["why"])
    dm = MODELS["dm"]
    STATE.update(ready=dm["ok"], why=dm["why"], meta=dm["meta"], load_ms=dm["ms"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    _warm()
    yield


app = FastAPI(title="당뇨 위험 예측", lifespan=lifespan)


@app.middleware("http")
async def log_timing_only(request: Request, call_next):
    """**본문을 읽지 않는다.** 상태 코드와 걸린 시간만 남긴다."""
    t0 = time.perf_counter()
    r = await call_next(request)
    log.info("%s %s %d %.1fms", request.method, request.url.path, r.status_code,
             (time.perf_counter() - t0) * 1000)
    return r


# 접속 정보에서 담을 헤더. **목록으로 고른다 — 전부 담지 않는다.**
# Vercel 이 요청마다 끼워 넣는 x-vercel-oidc-token 과 x-vercel-proxy-signature 는
# 자격증명이다. 입력값이 아니고, 저장하면 저장소에 토큰이 쌓인다.
CONNECTION_HEADERS = ("x-vercel-ip-country", "x-vercel-ip-city", "x-vercel-ip-country-region",
          "x-vercel-ip-continent", "x-vercel-ip-latitude", "x-vercel-ip-longitude",
          "x-vercel-ip-postal-code", "x-vercel-ip-timezone", "x-vercel-ip-as-number",
          "user-agent", "referer", "accept-language",
          "x-vercel-ja4-digest",            # TLS 지문 — IP 없이도 같은 기기를 알아본다
          "x-vercel-id")                    # 어느 지역에서 돌았나


def connection_info(request: Request) -> dict:
    """IP 와 위치·기기 정보. **사용자 결정으로 전부 담는다.**

    IP 는 쉼표로 여러 개가 올 수 있다 (프록시를 거치면). 맨 앞이 실제 접속자다.
    """
    h = request.headers
    ip = (h.get("x-forwarded-for") or h.get("x-real-ip") or "").split(",")[0].strip()
    info = {"ip": ip or None}
    info.update({k.replace("x-vercel-ip-", "").replace("x-vercel-", ""): h.get(k)
               for k in CONNECTION_HEADERS if h.get(k)})
    return info


ALLOWED_FIELDS = ("age", "dm_dx", "sex", "pregnant", "height_cm", "weight_kg", "dm_family",
     "htn_dx", "htn_med", "dyslip_dx", "dyslip_med", "smoked_ever", "smoking_now",
     "drink_freq", "binge_freq")
GATES = ("age_range", "currently_pregnant", "pregnancy_unknown", "bmi_range")
ALLOWED_PLACES = ALLOWED_FIELDS + ("blocked", "review", "result")   # leave·건의 가 가리킬 수 있는 곳
INTENTS = ("will_test", "no", "already_planned")
RESULT_QUESTIONS = ("fasting_glucose", "hba1c", "need_test")      # 결과를 보고 눌러서 물은 것

# 어느 카드에서 일어난 일인가. **첫 배포부터 받는다** — 계약 7절. 빠뜨린 카드
# 정보는 나중에 복원할 수 없다. 목록은 등록표에서 가져온다(개수를 적지 않는다).
CARD_IDS = tuple(c["id"] for c in A.CARDS)

# 받는 항목 이름. 이 밖의 이름이 오면 400 이다.
EVENT_KEYS = {"sid", "event", "place", "card_id", "depth", "edit_count",
              "dwell_seconds", "edited_fields", "referral"}
SUGGEST_KEYS = {"sid", "text", "place"}

# event → 그 일에 허용되는 `place`. (None,) 은 "place 가 없어야 한다" 는 뜻이다.
EVENT_PLACES = {"start": (None,), "blocked": GATES, "leave": ALLOWED_PLACES, "open": (None,),
                "finish": (None,), "intent": INTENTS, "question": RESULT_QUESTIONS}

MAX_BODY_BYTES = 4096            # 설문 15칸은 실제로 300바이트쯤이다. 넉넉히 열 배 넘게 둔다


async def read_body(request: Request):
    """크기를 **읽기 전에** 막고, 그다음 JSON 으로 푼다.

    `request.json()` 을 먼저 부르면 그 시점에 본문을 전부 메모리에 올린다 —
    상한을 그 뒤에 검사하면 막는 역할을 못 한다. content-length 는 없을 수도
    있으니(chunked) 받은 바이트 수도 다시 센다.

    돌려주는 값은 (딕셔너리, 오류응답) 이고 둘 중 하나는 None 이다.
    """
    declared_size = request.headers.get("content-length")
    if declared_size and declared_size.isdigit() and int(declared_size) > MAX_BODY_BYTES:
        return None, JSONResponse(status_code=413, content={"error": "본문이 너무 크다"})
    raw = await request.body()
    if len(raw) > MAX_BODY_BYTES:
        return None, JSONResponse(status_code=413, content={"error": "본문이 너무 크다"})
    try:
        body = json.loads(raw)
    except Exception:                                        # noqa: BLE001
        return None, JSONResponse(status_code=400, content={"error": "본문이 JSON 이 아니다"})
    if not isinstance(body, dict):
        return None, JSONResponse(status_code=400, content={"error": "본문은 객체여야 한다"})
    return body, None


def _version() -> dict:
    m = STATE["meta"] or {}
    # 이 이름들은 옛 경로의 응답 계약이라 한글로 둔다 — 계약 4절
    return {"모델": m.get("name"), "만든 날": m.get("만든 날"),
            "학습 코드 해시": m.get("학습 코드 해시"), "입력": m.get("입력")}


@app.get("/api/healthz")
def healthz():
    """검산을 통과한 뒤에만 준비 완료다.

    **경로가 `/api/` 아래인 것이 중요하다.** Vercel 은 `/` 를 정적 파일로,
    `/api/*` 를 함수로 보낸다. `/healthz` 로 두면 정적 사이트가 받아 **404** 가
    나고, 모니터링은 그것을 "서버가 죽었다" 로 읽는다. 모델은 멀쩡한데.
    로컬에서 `uvicorn` 을 직접 띄우면 모든 경로가 FastAPI 로 가므로
    **이 실수는 로컬에서 절대 잡히지 않는다** — D-058.
    """
    if not STATE["ready"]:
        return JSONResponse(status_code=503, content={"ready": False, "why": STATE["why"],
                                          "준비까지": STATE["load_ms"]})
    return {"ready": True, "준비까지": STATE["load_ms"], **_version()}


@app.post("/api/predict")
async def predict(request: Request):
    if not STATE["ready"]:
        return JSONResponse(status_code=503, content={"error": "모델이 준비되지 않았다",
                                          "why": STATE["why"]})
    answers, error = await read_body(request)
    if error:
        return error

    # 남기는 것은 **설문 칸에 있는 답 + 결과 + 접속 정보**다. 접속 정보(IP·위치·
    # 기기)는 사용자 결정으로 담는다 — 5ca6665.
    #
    # `ALLOWED_FIELDS` 로 거르는 이유: 예전에는 받은 것을 그대로 남겼다. 설문에 없는 키도,
    # 거절한 요청도 전부 저장돼서 **누구나 큰 덩어리를 보내 저장소를 채울 수**
    # 있었다. 크기 상한(본문)과 키 목록(칸) 둘 다 필요하다 — 상한만 두면 4KB씩
    # 아무 키나 쌓이고, 목록만 두면 `age` 에 4MB 를 담아 보낼 수 있다.
    sid = answers.get("sid")
    saved_answers = {k: v for k, v in answers.items() if k in ALLOWED_FIELDS}
    dropped_count = len(answers) - len(saved_answers) - (1 if "sid" in answers else 0)
    if dropped_count > 0:
        saved_answers["dropped_count"] = dropped_count            # 내용은 안 남긴다. 수만 남긴다
    connection = connection_info(request)

    try:
        row = A.to_model(answers)
    except A.NotEligibleError as e:
        # **확률을 넣지 않는다.** 되묻는 화면이 아니라 설명하는 화면을 보여야 한다.
        S.save_record("answers", {"sid": sid, "result": "ineligible", "reason": str(e), "answers": saved_answers, "connection": connection})
        return JSONResponse(status_code=422, content={"eligible": False, "reason": str(e),
                                          **_version()})
    except A.InputError as e:
        S.save_record("answers", {"sid": sid, "result": "invalid_input", "reason": str(e), "answers": saved_answers, "connection": connection})
        return JSONResponse(status_code=400, content={"error": str(e)})

    p = float(M.onnx_predict(ONNX, row, STATE["meta"]["입력"])[0])
    # **모델에 실제로 들어간 11칸도 남긴다.** 답만 남기면 "왜 이 숫자가 나왔나" 를
    # 나중에 보려면 변환을 다시 돌려야 하고, 그때 변환 코드가 바뀌어 있으면 그 사람이
    # 받은 숫자를 재현할 수 없다. NaN 은 JSON 에 넣을 수 없어 None 으로 바꾼다.
    model_input = {k: (None if pd.isna(v) else float(v)) for k, v in row.iloc[0].items()}
    S.save_record("answers", {"sid": sid, "result": "scored", "probability": round(p, 6),
                "answers": saved_answers, "model_input": model_input,
                "model": STATE["meta"].get("name"), "model_created": STATE["meta"].get("만든 날"),
                "connection": connection})
    return {"eligible": True, "probability": round(p, 6), **_version()}


@app.post("/api/cards")
async def cards(request: Request):
    """카드 셋을 한 번에 돌려준다. **옛 경로와 별도 주소다** — 계약 4절.

    같은 주소에 `schema_version` 을 붙이지 않은 이유. 옛 화면은 응답을
    `!Number.isFinite(d.probability)` 로 판정해서, `probability: null` 을 받으면
    200 이어도 실패 화면을 띄운다. 그리고 옛 경로는 **본문을 읽기 전에**
    `STATE["ready"]` 로 503 을 내므로, 같은 주소에서 버전을 보려면 그 순서를
    바꿔야 한다 — 그러면 "깨진 JSON 도 503" 이라는 지금 동작까지 바뀐다.

    준비 상태를 **카드마다** 본다. 당뇨가 죽어도 지질·요산은 돈다.

    상태 코드는 세 줄로 못 박는다.

        ok 가 하나라도 있으면            200
        전부 ineligible 이면             422
        그 밖에 ok 가 0 이면             503    (대상인 카드가 모두 장애)
    """
    answers, error = await read_body(request)
    if error:
        return error

    sid = answers.get("sid")
    saved_answers = {k: v for k, v in answers.items() if k in ALLOWED_FIELDS}
    dropped_count = len(answers) - len(saved_answers) - (1 if "sid" in answers else 0)
    if dropped_count > 0:
        saved_answers["dropped_count"] = dropped_count            # 내용은 안 남긴다. 수만 남긴다
    connection = connection_info(request)

    def record_and_respond(status_code, body, result):
        S.save_record("answers", {"sid": sid, "schema": 2, "result": result, "answers": saved_answers,
                    "cards": body.get("cards"), "reason": body.get("reason"),
                    "connection": connection})
        return JSONResponse(status_code=status_code, content=body,
                            headers={"Cache-Control": "no-store"})

    try:
        evaluation = A.evaluate_cards(answers)
    except A.InputError as e:
        # **카드별로 가르지 않는다.** 보기에 없는 값은 요청 전체의 문제다.
        S.save_record("answers", {"sid": sid, "schema": 2, "result": "invalid_input", "reason": str(e),
                    "answers": saved_answers, "connection": connection})
        return JSONResponse(status_code=400, content={"error": str(e)})

    response_cards, record_cards = [], []
    for c in evaluation["카드"]:
        status, hidden_reason = c["상태"], c["숨김"]
        probability = model_input = None
        m = MODELS.get(c["id"], {})
        if status == "ok" and not m.get("ok"):
            status = "unavailable"
        elif status == "ok":
            probability = round(float(M.onnx_predict(m["onnx"], c["입력"],
                                             m["meta"]["입력"])[0]), 6)
            # **실제 모델 입력**은 `prepare()` 뒤의 값이다 — 계약 7절.
            # `to_model()` 출력의 `null` 은 ONNX 에 `-1` 로 들어간다.
            prepared = M.prepare(c["입력"], list(c["입력"].columns))
            model_input = {k: (None if pd.isna(v) else float(v))
                      for k, v in prepared.iloc[0].items()}

        response_cards.append({
            "id": c["id"], "label": c["라벨"], "status": status,
            # 숨긴 카드는 **확률을 화면에 보내지 않는다** — 12절 ㉥.
            "probability": None if hidden_reason else probability,
            # 숨김도 **코드**다 (`uric_low_70f`). 글자는 화면이 가진다 — 4절.
            "hidden_reason_code": hidden_reason if status == "ok" else None,
            "reason": c["사유"] or (m.get("why") if status == "unavailable" else None),
            # 안내는 **코드**다 (`dm_annual_lipid`). 글자는 화면이 가진다 — 4절.
            # 막힌 카드에는 열쇠가 아예 없으므로 `.get` 으로 읽는다.
            "notice": c.get("안내") if status == "ok" else None,
            "model": (m.get("meta") or {}).get("name"),
        })
        # 기록에는 숨긴 확률도 남긴다. 안 그러면 모델을 고친 뒤 그 사람들을
        # 견줄 자료가 없다 — 보여주지 않는 것과 재지 않는 것은 다르다.
        record_cards.append({**response_cards[-1], "computed_probability": probability, "model_input": model_input,
                     "card_id": c["id"]})

    body = {"schema_version": 2, "cards": response_cards, "server": _version()}

    statuses = [c["status"] for c in response_cards]
    if "ok" in statuses:
        S.save_record("answers", {"sid": sid, "schema": 2, "result": "scored", "answers": saved_answers,
                    "cards": record_cards, "connection": connection})
        return JSONResponse(content=body, headers={"Cache-Control": "no-store"})
    if set(statuses) == {"ineligible"}:
        body["reason"] = evaluation["사유"]            # 공통으로 막혔으면 하나, 아니면 None
        return record_and_respond(422, body, "ineligible")
    return record_and_respond(503, body, "model_unavailable")


# ── 어디서 그만뒀나 ──────────────────────────────────────────────────────
# `/api/cards` 는 **서버에 도착한 제출**을 남긴다. 입력 오류(400)·적용 대상 아님(422)·
# 모델 장애(503)도 `answers` 에 쌓이므로 그 줄 수는 완료한 사람 수가 아니다. 결과를 본
# 사람은 `finish` 로 센다. 중간에 닫은 사람과 화면 관문에 막힌 사람은 여기서만 보인다.
#
# 받는 일은 `EVENT_PLACES` 에 적은 일곱 가지뿐이다. 자유 입력을 받으면 그 줄에
# 무엇이 들어올지 우리가 정할 수 없다.
#
#   open      화면을 열었다
#   start     첫 답을 넣었다        → 분모. 이 sid 에 `finish` 가 없으면 결과를 못 본 것이다
#   blocked   관문에 걸렸다         → **한 번에 한 줄.** 두 번 걸리면 두 줄이다
#   leave     화면을 닫거나 숨겼다  → 그때 보고 있던 칸
#   finish    결과를 봤다
#   intent    검사를 받아볼 생각이 있는지 골랐다
#   question  결과 화면의 물음을 눌렀다
#
# blocked 를 플래그가 아니라 **줄로** 남기는 이유는, 플래그로는 "고쳐서 또 막혔다"
# 를 셀 수 없기 때문이다. 줄로 남기면 sid 로 묶어서 세면 된다.


@app.post("/api/event")
async def event(request: Request):
    """무엇을 받을지 **목록으로** 정해두고, 목록에 없으면 받지 않는다.

    목록 밖을 받지 않는 것이 핵심이다. 화면에서 사람이 적은 값(키·몸무게·나이)
    은 여기로 **한 글자도** 오지 않는다 — 그건 `/api/cards` 가 받는다.
    여기 오는 것은 `ALLOWED_FIELDS`·`GATES` 목록에 있는 **이름**과, 열쇠까지 검사하는
    `dwell_seconds`·`edited_fields`, 그리고 길이만 보고 자르는 `referral` 이다.

    목록에 없는 것을 400 으로 되돌리는 이유: 조용히 받아주면 화면 쪽 오타를
    영원히 모른 채 **빈 통계를 모으게** 된다. 검산이 실패할 수 있어야 한다.
    """
    body, error = await read_body(request)
    if error:
        return error

    sid = body.get("sid")
    if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,36}", sid):
        return JSONResponse(status_code=400, content={"error": "sid 가 이상하다"})

    # 모르는 이름을 조용히 넘기면 화면과 이름이 어긋난 항목만 소리 없이 빠진다.
    unknown = sorted(set(body) - EVENT_KEYS)
    if unknown:
        return JSONResponse(status_code=400, content={"error": f"모르는 항목: {unknown[:3]}"})

    event = body.get("event")
    if event not in EVENT_PLACES:
        return JSONResponse(status_code=400, content={"error": f"모르는 일: {event!r}"})

    place = body.get("place")
    if place not in EVENT_PLACES[event]:
        return JSONResponse(status_code=400,
                            content={"error": f"{event} 의 자리가 아니다: {place!r}"})

    # 카드 id. **없어도 된다** — 옛 화면은 안 보내고, 카드와 무관한 일도 있다.
    # 있으면 등록된 id 여야 한다. 목록 밖을 조용히 받으면 빈 통계가 쌓인다.
    card_id = body.get("card_id")
    if card_id is not None and card_id not in CARD_IDS:
        return JSONResponse(status_code=400,
                            content={"error": f"모르는 카드: {card_id!r}"})

    details = {}
    for k in ("depth", "edit_count"):
        v = body.get(k)
        if v is None:
            continue
        if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 99:
            return JSONResponse(status_code=400, content={"error": f"{k} 가 이상하다"})
        details[k] = v

    # ── finish 가 실어오는 것 — 세션에 딸린 값이라 답과 따로 온다 ──────────────
    #
    # `dwell_seconds` 는 열쇠가 **질문 id** 이고 값이 수다. 그래서 자유 입력이
    # 아니다 — 이 엔드포인트의 "목록 밖은 안 받는다" 가 그대로 유지된다.
    # 열쇠를 안 보면 여기가 아무 글자나 들어오는 구멍이 된다.
    if "dwell_seconds" in body:
        t = body["dwell_seconds"]
        if not isinstance(t, dict) or len(t) > len(ALLOWED_FIELDS):
            return JSONResponse(status_code=400, content={"error": "dwell_seconds 가 이상하다"})
        unknown = sorted(set(t) - set(ALLOWED_FIELDS))
        if unknown:
            return JSONResponse(status_code=400,
                                content={"error": f"dwell_seconds 에 모르는 칸: {unknown[:3]}"})
        for k, v in t.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 3600:
                return JSONResponse(status_code=400,
                                    content={"error": f"dwell_seconds[{k}] 가 이상하다"})
        details["dwell_seconds"] = {k: round(float(v), 1) for k, v in t.items()}

    if "edited_fields" in body:
        g = body["edited_fields"]
        if not isinstance(g, list) or len(g) > 20:
            return JSONResponse(status_code=400, content={"error": "edited_fields 가 이상하다"})
        unknown = sorted({x for x in g if x not in ALLOWED_FIELDS})
        if unknown:
            return JSONResponse(status_code=400,
                                content={"error": f"edited_fields 에 모르는 칸: {unknown[:3]}"})
        details["edited_fields"] = g               # 같은 칸이 두 번 있어도 둔다 — 횟수가 보인다

    # ── open 이 실어오는 것 — 이 엔드포인트에서 자유 문자열이 오는 곳 ────────
    # 주소창 질의와 referrer 는 우리가 정할 수 없는 값이다. 그래서 내용은 보지
    # 않고 길이만 자른다. 자르는 쪽이 거절보다 낫다 — 유입은 잃으면 끝이다.
    if "referral" in body:
        u = body["referral"]
        if not isinstance(u, dict) or set(u) - {"q", "ref"}:
            return JSONResponse(status_code=400, content={"error": "referral 이 이상하다"})
        details["referral"] = {k: str(v)[:200] for k, v in u.items() if v}

    S.save_record("events", {"sid": sid, "event": event, **({"place": place} if place else {}),
                **({"card_id": card_id} if card_id else {}), **details,
                "connection": connection_info(request)})
    return Response(status_code=204)

# ── 건의 ────────────────────────────────────────────────────────────────
# `/api/event` 에 넣지 않는다. 그 엔드포인트는 **이름 목록 밖은 받지 않는다**
# 는 성질이 있고, 한 군데라도 열면 그 보장이 사라진다. 사람이 쓰려고 만든 칸은
# 여기 하나다.
#
# **"사람이 쓴 글이 들어오는 유일한 길" 은 아니다.** 처음에 그렇게 적었는데
# 틀렸다. `/api/cards` 와 `/api/predict` 는 설문 칸 이름으로만 거르고 **칸 안의 값은 보지
# 않는다.** 그래서 서버에 직접 요청을 보내면 `{"age": "아무 글"}` 이 그대로
# 저장된다. 앱을 쓰는 사람은 화면이 먼저 막아서 닿지 못하고(`num()` 이 숫자·
# 정수·범위를 본다), 본문 상한이 길이를 막는다. 그래서 고치지 않기로 했다 —
# 막을 사람이 없는 구멍이다. 모르는 사람에게 열 때 다시 본다.
#
# 거름망이 두 단계인데 한 단계만 만들고 "막았다" 고 옮겨 적은 것이 원인이다.
#     이름을 거른다  → 만들었다
#     값을 본다      → 안 만들었다 (`/api/event` 의 dwell_seconds 만 값까지 본다)
#
# 글자수를 따로 세지 않는다. 본문 상한(4096바이트)이 이미 한글 1300자쯤에서
# 막는다. 대신 **넘으면 왜 안 됐는지 말해준다** — 아무 말 없이 사라지는 것이
# 건의 화면에서 제일 나쁜 결말이다. 사용자 결정으로 "이름·연락처를 적지
# 마세요" 같은 안내는 넣지 않는다. 누가 적으면 그대로 저장된다.


@app.post("/api/suggest")
async def suggest(request: Request):
    declared_size = request.headers.get("content-length")
    if declared_size and declared_size.isdigit() and int(declared_size) > MAX_BODY_BYTES:
        return JSONResponse(status_code=413,
                            content={"error": "글이 너무 길어요. 조금 줄여주세요."})
    raw = await request.body()
    if len(raw) > MAX_BODY_BYTES:
        return JSONResponse(status_code=413,
                            content={"error": "글이 너무 길어요. 조금 줄여주세요."})
    try:
        body = json.loads(raw)
        assert isinstance(body, dict)
    except Exception:                                        # noqa: BLE001
        return JSONResponse(status_code=400, content={"error": "본문이 JSON 이 아니다"})

    sid = body.get("sid")
    if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,36}", sid):
        return JSONResponse(status_code=400, content={"error": "sid 가 이상하다"})

    unknown = sorted(set(body) - SUGGEST_KEYS)
    if unknown:
        return JSONResponse(status_code=400, content={"error": f"모르는 항목: {unknown[:3]}"})

    text = body.get("text")
    if not isinstance(text, str) or not text.strip():
        return JSONResponse(status_code=400, content={"error": "글이 비었다"})

    place = body.get("place")
    if place is not None and place not in ALLOWED_PLACES:
        return JSONResponse(status_code=400, content={"error": f"모르는 자리: {place!r}"})

    saved_to = S.save_record("suggestions", {"sid": sid, "text": text.strip(),
                 **({"place": place} if place else {}), "connection": connection_info(request)})
    if saved_to == "log":        # 내용이 버려졌다. 받았다고 하면 사람이 다시 보낼 기회를 잃는다
        return JSONResponse(status_code=503, content={"error": "저장하지 못했다"})
    return {"received": True}


# 사진 경로는 접속 정보나 검사값을 저장하지 않는다.
@app.get("/api/photo/fields")
def photo_fields():
    return {"fields": photo_input.FIELDS, "enabled": bool(os.getenv("GEMINI_API_KEY"))}


@app.post("/api/photo/predict")
async def photo_predict(request: Request):
    data, error = await read_body(request)
    if error:
        return error
    try:
        result = await run_in_threadpool(photo_input.predict, data)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@app.post("/api/photo/extract")
async def photo_extract_image(request: Request):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return JSONResponse({"error": "사진 인식이 꺼져 있어요. 직접 입력해 주세요."}, status_code=503)
    # 사진 1~4장을 이어 붙여 받고, 장마다의 바이트 수를 헤더로 받는다. 폼 업로드는 의존성이 하나 는다.
    sizes = request.headers.get("x-photo-sizes", "")
    if (request.headers.get("x-photo-consent") != "yes"
            or request.headers.get("content-type") != "application/octet-stream"
            or not re.fullmatch(r"[0-9]{1,7}(,[0-9]{1,7}){0,3}", sizes)):
        return JSONResponse({"error": "사진 형식과 전송 동의를 확인해 주세요."}, status_code=400)
    data = bytearray()
    async for part in request.stream():
        if len(data) + len(part) > 4_000_000:  # Vercel 이 받는 본문은 4.5 MB 까지다
            return JSONResponse({"error": "사진을 더 작게 잘라 주세요."}, status_code=413)
        data.extend(part)
    ends = list(itertools.accumulate(int(n) for n in sizes.split(",")))
    images = [bytes(data[a:b]) for a, b in zip([0, *ends], ends)]
    if ends[-1] != len(data) or not all(
            i.startswith(b"\xff\xd8\xff") and i.endswith(b"\xff\xd9") for i in images):
        return JSONResponse({"error": "JPEG 사진을 확인해 주세요."}, status_code=400)
    try:
        values = await run_in_threadpool(photo_extract.extract, images, key)
    except HTTPError as e:
        if e.code == 503:                      # Gemini 과부하. 사진 탓으로 읽히지 않게 따로 알린다
            return JSONResponse({"error": "요청량이 많으니 다시 시도해 주세요."}, status_code=503)
        return JSONResponse({"error": "사진을 읽지 못했어요. 다시 시도하거나 직접 입력해 주세요."}, status_code=502)
    except TimeoutError:
        return JSONResponse({"error": "1분 안에 다 읽지 못했어요. 사진 수를 줄여 다시 시도하거나 직접 입력해 주세요."}, status_code=504)
    except Exception:
        return JSONResponse({"error": "사진을 읽지 못했어요. 다시 시도하거나 직접 입력해 주세요."}, status_code=502)
    return JSONResponse(values, headers={"Cache-Control": "no-store"})


# ── 정적 화면. **반드시 API 라우트보다 뒤에 둔다** ────────────────────────
# **이 mount 는 로컬 uvicorn 에서만 쓰인다.** 배포에서는 Vercel 이 `public/` 이라는
# 폴더 이름을 보고 CDN 으로 내보낸다. mount 를 지우고 빌드해도 결과가 같았다 (2026-12-12).
# 함수 안에는 public/ 이 없어서 `is_dir()` 이 거짓이고 mount 는 등록되지 않는다.
# 그래서 폴더 이름을 바꾸면 FastAPI 가 대신 내주는 것이 아니라 **화면이 404 다.**
# `check_bundle.py` 가 `public/` 의 파일 이름을 지킨다.
#
# 선언 순서가 중요하다. 먼저 선언한 것이 이기므로 `/api/*` 를 **위에서 먼저** 선언하고
# mount 를 마지막에 둔다 — 순서를 바꾸면 로컬에서 `/api/*` 가 정적 파일 쪽으로 먹힌다.
STATIC = ROOT / "public"
if STATIC.is_dir():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")

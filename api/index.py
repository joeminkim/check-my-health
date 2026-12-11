"""당뇨 위험 예측 API.

**sklearn 을 쓰지 않는다.** 예측은 `models/dm_risk_v1.onnx` 와 `onnxruntime` 으로만
한다. sklearn 경로는 scipy 까지 270 MB, ONNX 경로는 197 MB 다 — 둘 다 Vercel 의
Python 상한 500 MB 안에 들지만, **덜 가져가면 cold start 가 짧고 버전에 묶이지
않는다** (D-056). 그래서 이 파일은 `prep/model.py` 에서
`prepare`·`onnx_predict`·`load_meta`·`verify_probabilities` 만 가져온다.

**원자료를 읽는 코드에 닿지 않는다.** `prep/data.py` 는 import 하지 않으며,
`prep/model.py` 안에서도 함수 안에서만 import 된다. `checks/check_api.py` 가
실제로 안 올라왔는지 확인한다.

**입력을 로그에 남기지 않는다.** 남기는 것은 상태 코드와 걸린 시간뿐이다.
건강 문항 열넷은 본인 것이고, 우리가 보관할 이유가 없다.

    uvicorn api.index:app --reload         로컬 실행
    python3 checks/check_deploy.py         배포 번들만으로 도는지 (빌드 때 돌린다)

파일 이름이 `index.py` 인 이유 — Vercel 의 FastAPI 프리셋이 `api/index.py` 의
`app` 을 진입점으로 자동 인식한다. 다른 파일에서 `app` 을 재수출만 하면
`FASTAPI_ENTRYPOINT_NOT_FOUND` 가 난다는 보고가 있어, 재수출 대신 이름을 옮겼다.
`vercel.json` 의 catch-all rewrite 는 쓰지 않는다 — `/(.*)` → `/api/index` 를
걸면 FastAPI 가 모든 요청에서 `/api/index` 를 받아 **실제 라우트가 전부 404** 가
된다는 보고가 여럿 있다 (D-059).
    python3 checks/check_api.py            검산
"""
from __future__ import annotations

import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prep"))

import app_input as A                                       # noqa: E402
import model as M                                           # noqa: E402

ONNX = ROOT / "models" / "dm_risk_v1.onnx"
TOL = 1e-6                      # ONNX 는 float32 로 계산한다

log = logging.getLogger("dm_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

# 준비 상태. 검산을 통과하기 전에는 확률을 돌려주지 않는다.
STATE: dict = {"ready": False, "why": "아직 시작하지 않았다", "meta": None, "load_ms": None}


def _warm() -> None:
    """모델을 올리고 **검산한다.** 통과하기 전에는 준비 완료라고 하지 않는다.

    검사하는 것은 "정해진 입력 여섯 줄에서 저장 당시와 같은 확률이 나오는가" 다.
    원자료가 없어도 되도록 합성 입력을 쓴다 — 검산용 여섯 줄은 보기 목록에서
    만든 것이고 실제 사람이 아니다 (D-051).
    """
    t0 = time.perf_counter()
    try:
        meta = M.load_meta()
        if not ONNX.exists():
            raise FileNotFoundError(f"{ONNX.name} 이 없다")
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
            M.onnx_predict(ONNX, pd.DataFrame(rows), cols),
            meta["검산용 기대 확률"], n, TOL, "시작 검산")
        STATE.update(ready=True, why=None, meta=meta,
                     load_ms=round((time.perf_counter() - t0) * 1000, 1))
        log.info("모델 준비 완료 %sms · 검산 최대 차이 %.2e", STATE["load_ms"], off)
    except Exception as e:                                   # noqa: BLE001
        STATE.update(ready=False, why=f"{type(e).__name__}: {e}",
                     load_ms=round((time.perf_counter() - t0) * 1000, 1))
        log.error("모델 준비 실패 %sms · %s", STATE["load_ms"], STATE["why"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    _warm()
    yield


app = FastAPI(title="당뇨 위험 예측", lifespan=lifespan)


@app.middleware("http")
async def 시간만_남긴다(request: Request, call_next):
    """**본문을 읽지 않는다.** 상태 코드와 걸린 시간만 남긴다."""
    t0 = time.perf_counter()
    r = await call_next(request)
    log.info("%s %s %d %.1fms", request.method, request.url.path, r.status_code,
             (time.perf_counter() - t0) * 1000)
    return r


def _version() -> dict:
    m = STATE["meta"] or {}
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
    try:
        answers = await request.json()
    except Exception:                                        # noqa: BLE001
        return JSONResponse(status_code=400, content={"error": "본문이 JSON 이 아니다"})
    if not isinstance(answers, dict):
        return JSONResponse(status_code=400, content={"error": "본문은 객체여야 한다"})

    try:
        row = A.to_model(answers)
    except A.적용대상아님 as e:
        # **확률을 넣지 않는다.** 되묻는 화면이 아니라 설명하는 화면을 보여야 한다.
        return JSONResponse(status_code=422, content={"eligible": False, "reason": str(e),
                                          **_version()})
    except A.입력오류 as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    p = float(M.onnx_predict(ONNX, row, STATE["meta"]["입력"])[0])
    return {"eligible": True, "probability": round(p, 6), **_version()}

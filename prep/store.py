"""남긴다. **어디에 남기는지는 이 파일만 안다.**

지금은 저장소가 없다. 그래서 세 군데를 **차례로** 시도한다.

    ① Upstash Redis   환경변수가 있으면. 영구히 남는다
    ② 파일            쓸 수 있으면. 로컬에서 돌릴 때
    ③ 표준출력         위 둘이 안 되면. Vercel 로그 — **1시간만 남는다**

왜 이렇게 두는가. Vercel 함수는 파일시스템이 **읽기전용**이고, 쓸 수 있는
`/tmp` 는 인스턴스가 죽으면 사라지고 인스턴스끼리 공유되지도 않는다. 그래서
"파일에 저장" 은 배포에서는 동작하지 않는다. 대신 자리를 만들어 두면
**Upstash 를 붙이는 순간 코드를 한 줄도 안 바꾸고** 영구 저장으로 올라간다.

쓰는 기능은 `LPUSH` 와 `LRANGE` **둘뿐**이다. 정렬 점수나 Redis 전용 자료형을
쓰면 다른 저장소로 옮길 때 잠긴다 — 둘만 쓰면 파일에도 DB에도 그대로 옮는다.

새 의존성이 없다. 표준 `urllib` 로 보낸다.

실행:  python3 prep/store.py        자체 검산
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
파일자리 = ROOT / "data" / "log"
보낼시간 = 2.0                                  # 초. 저장이 느려도 응답을 붙잡지 않는다


def _업스태시(열쇠: str, 줄: str) -> bool:
    url = os.environ.get("KV_REST_API_URL") or os.environ.get("UPSTASH_REDIS_REST_URL")
    tok = os.environ.get("KV_REST_API_TOKEN") or os.environ.get("UPSTASH_REDIS_REST_TOKEN")
    if not (url and tok):
        return False
    요청 = urllib.request.Request(
        url.rstrip("/"),
        data=json.dumps(["LPUSH", 열쇠, 줄]).encode(),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
        method="POST")
    try:
        with urllib.request.urlopen(요청, timeout=보낼시간) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, TimeoutError):
        return False                            # 저장 실패가 예측을 막지 않는다


def _파일(열쇠: str, 줄: str) -> bool:
    try:
        파일자리.mkdir(parents=True, exist_ok=True)
        with (파일자리 / f"{열쇠}.jsonl").open("a", encoding="utf-8") as f:
            f.write(줄 + "\n")
        return True
    except OSError:
        return False                            # Vercel 은 읽기전용이라 여기로 온다


def 기록(종류: str, 내용: dict) -> str:
    """한 줄 남긴다. 돌려주는 값은 **어디에 남겼는지** — upstash · file · log.

    실패해도 예외를 내지 않는다. 저장이 안 되는 것보다 예측이 멈추는 것이 나쁘다.
    """
    줄 = json.dumps({"때": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
                     "종류": 종류, **내용}, ensure_ascii=False, separators=(",", ":"))
    if _업스태시(종류, 줄):
        return "upstash"
    if _파일(종류, 줄):
        return "file"
    print(f"[기록:{종류}] {줄}", flush=True)     # 마지막 수단 — 1시간만 남는다
    return "log"


def 읽기(종류: str, 몇개: int = 50) -> list[dict]:
    """최근 것부터 꺼낸다. Upstash 가 있으면 거기서, 없으면 파일에서."""
    url = os.environ.get("KV_REST_API_URL") or os.environ.get("UPSTASH_REDIS_REST_URL")
    tok = os.environ.get("KV_REST_API_TOKEN") or os.environ.get("UPSTASH_REDIS_REST_TOKEN")
    if url and tok:
        요청 = urllib.request.Request(
            url.rstrip("/"),
            data=json.dumps(["LRANGE", 종류, 0, 몇개 - 1]).encode(),
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            method="POST")
        with urllib.request.urlopen(요청, timeout=보낼시간) as r:
            return [json.loads(x) for x in json.load(r)["result"]]
    p = 파일자리 / f"{종류}.jsonl"
    if not p.exists():
        return []
    줄들 = p.read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in reversed(줄들[-몇개:])]


if __name__ == "__main__":
    ok = bad = 0

    def chk(label, cond, note=""):
        global ok, bad
        ok, bad = (ok + 1, bad) if cond else (ok, bad + 1)
        print(f"  {'✅' if cond else '❌'} {label} {note}")

    종류 = "_자체검산"
    (파일자리 / f"{종류}.jsonl").unlink(missing_ok=True)

    어디 = 기록(종류, {"값": 1, "글": "한글도 그대로"})
    chk(f"남겼다 ({어디})", 어디 in ("upstash", "file", "log"))

    기록(종류, {"값": 2})
    되읽기 = 읽기(종류, 10)
    chk("두 줄이 들어갔다", len(되읽기) == 2, f"{len(되읽기)}줄")
    chk("최근 것이 먼저 나온다", 되읽기 and 되읽기[0].get("값") == 2)
    chk("한글이 깨지지 않는다", any(d.get("글") == "한글도 그대로" for d in 되읽기))
    chk("때가 붙는다", 되읽기 and "때" in 되읽기[0])

    # 저장이 안 되는 상황에서도 예외를 내지 않아야 한다
    원래, globals()["_파일"] = _파일, lambda *a: False
    원래업, globals()["_업스태시"] = _업스태시, lambda *a: False
    chk("둘 다 막혀도 터지지 않는다", 기록(종류, {"값": 3}) == "log")
    globals()["_파일"], globals()["_업스태시"] = 원래, 원래업

    (파일자리 / f"{종류}.jsonl").unlink(missing_ok=True)
    print(f"\n{ok}/{ok + bad} 통과")
    sys.exit(1 if bad else 0)

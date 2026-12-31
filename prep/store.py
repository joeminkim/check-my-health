"""남긴다. **어디에 남기는지는 이 파일만 안다.**

세 군데를 **차례로** 시도한다. 배포에서는 ①을 쓴다.

    ① Upstash Redis   환경변수가 있으면. 만료를 두지 않는다
    ② 파일            쓸 수 있으면. 로컬에서 돌릴 때
    ③ 표준출력         위 둘이 안 되면. **내용은 버리고** 실패한 사실과 세션 ID 만 찍는다

왜 이렇게 두는가. Vercel 함수는 파일시스템이 **읽기전용**이고, 쓸 수 있는
`/tmp` 는 인스턴스가 죽으면 사라지고 인스턴스끼리 공유되지도 않는다. 그래서
"파일에 저장" 은 배포에서는 동작하지 않는다. Upstash 환경변수가 없는 곳(로컬)에서는
코드를 바꾸지 않아도 파일로 남는다.

쓰는 기능은 `LPUSH` 와 `LRANGE` **둘뿐**이다. 정렬 점수나 Redis 전용 자료형을
쓰면 다른 저장소로 옮길 때 잠긴다 — 둘만 쓰면 파일에도 DB에도 그대로 옮는다.

새 의존성이 없다. 표준 `urllib` 로 보낸다.

실행:  python3 prep/store.py        자체 검산
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "data" / "log"
SEND_TIMEOUT = 2.0                                  # 초. 저장이 느려도 응답을 붙잡지 않는다


def _push_upstash(key: str, line: str) -> bool:
    url = os.environ.get("KV_REST_API_URL") or os.environ.get("UPSTASH_REDIS_REST_URL")
    tok = os.environ.get("KV_REST_API_TOKEN") or os.environ.get("UPSTASH_REDIS_REST_TOKEN")
    if not (url and tok):
        return False
    request = urllib.request.Request(
        url.rstrip("/"),
        data=json.dumps(["LPUSH", key, line]).encode(),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
        method="POST")
    try:
        with urllib.request.urlopen(request, timeout=SEND_TIMEOUT) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, TimeoutError):
        return False                            # 저장 실패가 예측을 막지 않는다


def _append_file(key: str, line: str) -> bool:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with (LOG_DIR / f"{key}.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return True
    except OSError:
        return False                            # Vercel 은 읽기전용이라 여기로 온다


def _list_name(kind: str, sid) -> str:
    """우리가 한 테스트는 `test_answers` 처럼 다른 목록에 남긴다. sid 는 검사 안 된 값일 수 있다."""
    return f"test_{kind}" if isinstance(sid, str) and sid.startswith("test-") else kind


def save_record(kind: str, content: dict) -> str:
    """한 줄 남긴다. 돌려주는 값은 **어디에 남겼는지** — upstash · file · log.

    실패해도 예외를 내지 않는다. 저장이 안 되는 것보다 예측이 멈추는 것이 나쁘다.
    """
    line = json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
                     "kind": kind, **content}, ensure_ascii=False, separators=(",", ":"))
    name = _list_name(kind, content.get("sid"))
    if _push_upstash(name, line):
        return "upstash"
    if _append_file(name, line):
        return "file"
    # 마지막 수단. **내용은 버리고 실패한 사실만 찍는다.**
    #
    # 예전에는 줄을 통째로 찍었다. Vercel 은 파일 쓰기가 안 되므로 Upstash 가
    # 실패하면 **바로 여기로 온다** — 답·IP·좌표가 실행 로그에 그대로 남는다.
    # 그 로그는 내보내기에도 안 잡히니 쓸 수도 없다. 쓸 수 없는 곳에 민감한
    # 내용만 퍼뜨리는 셈이다. 그 한 건을 잃는 쪽이 낫다.
    print(f"[기록실패:{kind}] sid={content.get('sid')} — 저장 못 함, 내용 버림", flush=True)
    return "log"


def read_records(kind: str, limit: int = 50) -> list[dict]:
    """최근 것부터 꺼낸다. Upstash 가 있으면 거기서, 없으면 파일에서.

    `limit=-1` 이면 전부. 내보낼 때 쓴다.
    """
    url = os.environ.get("KV_REST_API_URL") or os.environ.get("UPSTASH_REDIS_REST_URL")
    tok = os.environ.get("KV_REST_API_TOKEN") or os.environ.get("UPSTASH_REDIS_REST_TOKEN")
    if url and tok:
        request = urllib.request.Request(
            url.rstrip("/"),
            data=json.dumps(["LRANGE", kind, 0, -1 if limit < 0 else limit - 1]).encode(),
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            method="POST")
        with urllib.request.urlopen(request, timeout=SEND_TIMEOUT) as r:
            return [json.loads(x) for x in json.load(r)["result"]]
    p = LOG_DIR / f"{kind}.jsonl"
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in reversed(lines if limit < 0 else lines[-limit:])]


# 브라우저는 모두 `Mozilla/` 로 시작한다. curl·Wget 같은 도구는 그렇지 않아 한꺼번에 걸린다.
# `Mozilla/` 로 시작하는 봇은 이름으로 거른다. 일반 브라우저인 척하면 못 거른다.
# 카카오톡 앱 안의 화면은 `KAKAOTALK`, 링크 미리보기를 긁는 쪽은 `kakaotalk-scrap` 이다.
AUTOMATED = re.compile(r"^(?!Mozilla/)|headless|(?<!cu)bot|crawl|spider|scrap", re.I)


def is_automated(d: dict) -> bool:
    """사람이 아닌 접속인가. **저장할 때 거르지 않고 셀 때만 쓴다** — 규칙이 틀려도 원본이 남는다."""
    agent = (d.get("connection") or {}).get("user-agent")
    return bool(agent and AUTOMATED.search(agent))          # 정보가 없으면 빼지 않는다


def flatten_record(d: dict) -> dict:
    """한 겹 펼친다 — `answers`·`model_input` 안의 칸을 `answers.age` 처럼 올린다. 표로 뽑으려고.

    `cards` 는 **목록**이라 카드 이름으로 한 겹 더 간다 (`cards.lipid.computed_probability`). 그래야
    한 요청이 표에서 한 줄로 남는다. schema 2 기록은 이름을 `card_id` 로도 `id` 로도
    쓴다 — 확률이 난 줄은 앞엣것, 전부 막힌 줄은 뒤엣것이다.

    카드 안의 `model_input` 11칸은 더 펼치지 않고 글자로 둔다. 세 카드의 입력은 쓰는 칸만
    다르고 값은 같아서, 카드마다 펼치면 같은 값이 열 수십 개로 늘어난다.
    """
    flat = {}
    for k, v in d.items():
        if isinstance(v, dict):
            flat.update({f"{k}.{k2}": v2 for k2, v2 in v.items()})
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            for c in v:
                card_name = c.get("card_id") or c.get("id") or "?"
                flat.update({
                    f"{k}.{card_name}.{k2}":
                        (json.dumps(v2, ensure_ascii=False) if isinstance(v2, dict) else v2)
                    for k2, v2 in c.items()})
        else:
            flat[k] = v
    return flat


def export_records(kind: str, fmt: str = "jsonl") -> str:
    """전부 뽑아 글자로 돌려준다. `jsonl` 은 원본 그대로, `csv` 는 한 겹 펼쳐서.

    **저장소가 무엇이든 같은 명령으로 뽑는다** — Upstash 든 파일이든 `read_records()` 가
    가린다. 그래서 다른 저장소로 옮기더라도 뽑는 방법은 바뀌지 않는다.
    """
    records = read_records(kind, -1)
    if fmt == "jsonl":
        return "\n".join(json.dumps(d, ensure_ascii=False) for d in records)
    if fmt == "csv":
        import csv
        import io
        flat_records = [flatten_record(d) for d in records]
        # 읽는 사람 순서로 둔다. 이름순으로 두면 "answers,connection…" 이 되어
        # 첫 칸이 무엇인지 매번 확인해야 한다.
        first_columns = ["time", "kind", "sid", "result", "probability", "reason", "model", "model_created",
                         "때", "종류", "결과", "확률", "이유", "모델", "모델날짜"]   # 옛 한글 기록
        present = {k for d in flat_records for k in d}
        columns = [k for k in first_columns if k in present] + sorted(
            present - set(first_columns), key=lambda k: (k.count("."), k))
        out = io.StringIO()
        w = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(flat_records)
        return out.getvalue().rstrip("\n")
    raise ValueError(f"모르는 꼴: {fmt} — jsonl 이나 csv")


if __name__ == "__main__":
    # 2026-12-31 전의 기록은 한글 이름(답·일·건의)의 목록에 따로 있다. `dump 답` 으로 뽑는다.
    # 뽑기:  python3 prep/store.py dump answers     원본 JSONL
    #        python3 prep/store.py dump answers csv 표로
    #        python3 prep/store.py dump test_answers 우리가 한 테스트
    if len(sys.argv) > 2 and sys.argv[1] == "dump":
        print(export_records(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "jsonl"))
        sys.exit(0)

    # **파일 길로 돌린다.** 환경변수가 있으면 자체검산이 Upstash 에 쓰레기를 쌓고
    # 그걸 지우지 않는다 — LPUSH/LRANGE 만 쓰기로 했으니 지울 수단도 없다.
    for env_name in ("KV_REST_API_URL", "KV_REST_API_TOKEN",
               "UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN"):
        os.environ.pop(env_name, None)

    ok = bad = 0

    def chk(label, cond, note=""):
        global ok, bad
        ok, bad = (ok + 1, bad) if cond else (ok, bad + 1)
        print(f"  {'✅' if cond else '❌'} {label} {note}")

    kind = "_자체검산"
    (LOG_DIR / f"{kind}.jsonl").unlink(missing_ok=True)

    saved_to = save_record(kind, {"값": 1, "글": "한글도 그대로"})
    chk(f"남겼다 ({saved_to})", saved_to in ("upstash", "file", "log"))

    save_record(kind, {"값": 2})
    reread = read_records(kind, 10)
    chk("두 줄이 들어갔다", len(reread) == 2, f"{len(reread)}줄")
    chk("최근 것이 먼저 나온다", reread and reread[0].get("값") == 2)
    chk("한글이 깨지지 않는다", any(d.get("글") == "한글도 그대로" for d in reread))
    chk("time 이 붙는다", reread and "time" in reread[0])

    # 저장이 안 되는 상황에서도 예외를 내지 않아야 한다
    original_append, globals()["_append_file"] = _append_file, lambda *a: False
    original_push, globals()["_push_upstash"] = _push_upstash, lambda *a: False
    chk("둘 다 막혀도 터지지 않는다", save_record(kind, {"값": 3}) == "log")

    # **마지막 수단이 내용을 흘리지 않나.** Vercel 에서는 파일이 막히므로 실제
    # 운영에서 여기로 온다. 찍은 줄에 답·IP 가 들어가면 실행 로그로 퍼진다.
    import io, contextlib
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        save_record(kind, {"sid": "s9", "answers": {"age": 52, "weight_kg": 74.5},
                  "connection": {"ip": "203.0.113.9", "city": "Seoul", "latitude": "37.56"}})
    printed = captured.getvalue()
    leaked = [v for v in ("52", "74.5", "203.0.113.9", "Seoul", "37.56", "age") if v in printed]
    chk("마지막 수단이 답·IP·위치를 안 찍는다", not leaked, f"(샜다: {leaked})" if leaked else "")
    chk("실패한 사실과 sid 는 찍는다", "기록실패" in printed and "s9" in printed)

    globals()["_append_file"], globals()["_push_upstash"] = original_append, original_push

    save_record(kind, {"값": 4, "answers": {"age": 52, "sex": "남"}, "model_input": {"bmi": 26.37}})
    j, c = export_records(kind, "jsonl"), export_records(kind, "csv")
    chk("jsonl 로 전부 뽑힌다", len(j.splitlines()) == 3, f"{len(j.splitlines())}줄")
    chk("csv 에 머리줄이 붙는다", c.splitlines()[0].startswith("time,"))
    chk("csv 가 속칸을 펼친다", "answers.age" in c and "model_input.bmi" in c)
    chk("csv 줄 수가 맞다", len(c.splitlines()) == 4, f"{len(c.splitlines())}줄")

    # schema 2 — `cards` 는 목록이다. 안 펼치면 표에 파이썬 목록이 통째로 들어가
    # 아무것도 못 센다. **숨긴 카드의 잰 값이 표까지 가는지**가 핵심이다 —
    # 응답에서는 비웠어도 기록에는 남겼으니, 뽑을 때도 남아야 한다.
    save_record(kind, {"값": 5, "result": "scored", "cards": [
        {"card_id": "lipid", "status": "ok", "probability": 0.385454,
         "computed_probability": 0.385454, "model_input": {"age": 75.0, "bmi": 24.8}},
        {"card_id": "uric", "status": "ok", "probability": None,
         "hidden_reason_code": "uric_low_70f", "computed_probability": 0.020357}]})
    c2 = export_records(kind, "csv")
    chk("csv 가 카드 목록을 카드별로 가른다",
        "cards.lipid.computed_probability" in c2 and "cards.uric.computed_probability" in c2)
    chk("숨긴 카드의 잰 값이 표에 남는다", "0.020357" in c2)
    chk("카드 안의 입력은 글자로 둔다", "cards.lipid.model_input" in c2 and "cards.lipid.model_input.age" not in c2)
    chk("한 요청이 표에서 한 줄이다", len(c2.splitlines()) == 5, f"{len(c2.splitlines())}줄")

    try:
        export_records(kind, "xml")
        chk("모르는 꼴을 막는다", False, "안 막았다")
    except ValueError:
        chk("모르는 꼴을 막는다", True)

    agents = {"Mozilla/5.0 (X11; Linux x86_64) HeadlessChrome/159.0": True, "curl/8.5.0": True, "Wget/1.21.3": True,
              "facebookexternalhit/1.1; kakaotalk-scrap/1.0": True, "Mozilla/5.0 (compatible; Googlebot/2.1)": True,
              "Mozilla/5.0 (iPhone) Safari/604.1 KAKAOTALK/26.4.2 (INAPP)": False,
              "Mozilla/5.0 (Macintosh) Chrome/159.0.0.0 Safari/537.36": False, None: False}
    chk("자동 접속만 가려낸다",
        all(is_automated({"connection": {"user-agent": a}}) == want for a, want in agents.items())
        and not is_automated({}))

    # 테스트가 실제 기록에 섞이면 통계가 조용히 틀린다
    test_file = LOG_DIR / f"test_{kind}.jsonl"
    test_file.unlink(missing_ok=True)
    before = len(read_records(kind, -1))
    pushed = []                                 # Upstash 로 갈 목록 이름. 운영은 이 길을 쓴다
    globals()["_push_upstash"] = lambda name, line: (pushed.append(name), False)[1]
    save_record(kind, {"sid": "test-abc"})
    chk("test- sid 는 테스트 목록에만 남는다",
        len(read_records(f"test_{kind}", -1)) == 1 and len(read_records(kind, -1)) == before
        and pushed == [f"test_{kind}"])
    for sid in ("abc-test-", None, 7):
        save_record(kind, {"sid": sid})
    chk("다른 sid 는 실제 목록에 남는다",
        len(read_records(kind, -1)) == before + 3 and len(read_records(f"test_{kind}", -1)) == 1
        and pushed[1:] == [kind] * 3)
    globals()["_push_upstash"] = original_push
    test_file.unlink(missing_ok=True)

    (LOG_DIR / f"{kind}.jsonl").unlink(missing_ok=True)
    print(f"\n{ok}/{ok + bad} 통과")
    sys.exit(1 if bad else 0)

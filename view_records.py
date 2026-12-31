"""저장된 기록을 눈으로 본다.

    python3 view_records.py            셋 다 꺼낸다
    python3 view_records.py answers    하나만
    python3 view_records.py --test     우리가 한 테스트만 (/?test=1 로 접속한 것)

봇과 `curl` 같은 자동 접속은 빼고 보여주고, 몇 줄을 뺐는지 적는다. 원본과 CSV 에는 남는다
(CSV 의 `automated` 칸). `--test` 에서는 빼지 않는다 — 우리 시험도 자동 브라우저로 한다.

하는 일 둘.
  1. 화면에 표로 찍는다 — **IP 는 가린다.** 이 출력이 대화 기록에 남을 수 있다
  2. data/export/*.csv 로 떨어뜨린다 — 가리지 않은 전체. Numbers·엑셀로 열면 된다

2026-12-31 전의 기록은 한글 이름(답·일·건의)의 목록에 있다 — `prep/store.py dump 답` 으로 본다.

`.env.local` 을 스스로 읽는다. 없으면 로컬 파일(`data/log/`)을 본다.
"""
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "prep"))

# .env.local 을 직접 읽는다 — 쉘에서 `set -a && . ./.env.local` 을 안 해도 되게.
env = ROOT / ".env.local"
if env.exists():
    import os
    for 줄 in env.read_text().splitlines():
        줄 = 줄.strip()
        if not 줄 or 줄.startswith("#") or "=" not in 줄:
            continue
        k, v = 줄.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    어디 = "Upstash"
else:
    어디 = "로컬 파일 (data/log/)"

import store as S  # noqa: E402

앞 = "test_" if "--test" in sys.argv else ""      # 목록과 CSV 이름 앞에 붙는다
종류들 = [a for a in sys.argv[1:] if a != "--test"] or ["answers", "events", "suggestions"]
for 종류 in 종류들:
    if 종류 in ("답", "일", "건의"):          # 항목 이름이 달라 여기서는 None 으로만 보인다
        sys.exit(f"'{종류}' 은 2026-12-31 전의 옛 기록이다. 이렇게 본다:\n"
                 f"  python3 prep/store.py dump {종류} csv\n"
                 "Upstash 의 것을 보려면 먼저:  set -a && . ./.env.local && set +a")
내보낼곳 = ROOT / "data" / "export"
내보낼곳.mkdir(parents=True, exist_ok=True)

print(f"보는 곳: {어디}\n")

for 종류 in 종류들:
    전부 = S.read_records(앞 + 종류, -1)
    줄들 = 전부 if 앞 else [d for d in 전부 if not S.is_automated(d)]
    뺀수 = len(전부) - len(줄들)
    print(f"━━━ {앞}{종류} · {len(줄들)}줄 " + (f"(자동 접속 {뺀수}줄 뺌) " if 뺀수 else "") + "━" * 40)
    if 종류 == "events":
        # sid 는 화면을 열 때마다 새로 생긴다. 그래서 사람 수가 아니라 방문 횟수다.
        # 결과지 화면은 이벤트를 보내지 않고, 배포 전의 기록은 한글 목록에 있어 여기서 빠진다.
        방문 = {e: len({d.get("sid") for d in 줄들 if d.get("event") == e}) for e in ("open", "start", "finish")}
        print(f"  Visit {방문['open']} · Response {방문['start']} · Result {방문['finish']}"
              "   (survey only, since 2026-12-31 15:16 KST)\n")
    if not 전부:
        print("  (없다)\n")
        continue

    for i, d in enumerate(줄들, 1):
        접속 = d.get("connection") or {}
        곳 = " · ".join(x for x in [접속.get("city"), 접속.get("country")] if x) or "모름"
        머리 = f"  [{i}] {str(d.get('time'))[:19]}  {d.get('sid')}"

        if 종류 == "answers":
            답 = d.get("answers") or {}
            칸 = {k: v for k, v in 답.items() if k != "dropped_count"}
            print(f"{머리}  {d.get('result')}"
                  + (f"  {float(d['probability'])*100:.1f}%" if d.get("probability") is not None else ""))
            print(f"       {곳} · {str(접속.get('user-agent', ''))[:48]}")
            # schema 2 는 확률이 맨 위가 아니라 카드마다 하나씩 있다. 숨긴 카드는
            # `computed_probability` 에 값이 있고 `probability` 가 None — **재기는 쟀고 보여주지
            # 않았다**는 뜻이라, 그 차이를 여기서 드러낸다.
            for c in d.get("cards") or []:
                잰값 = c.get("computed_probability", c.get("probability"))
                딱지 = (c.get("hidden_reason_code") or c.get("notice")
                       or str(c.get("reason") or "")[:52])
                print(f"       {str(c.get('card_id') or c.get('id') or '?'):6}"
                      f" {str(c.get('status', '')):11}"
                      + (f"{잰값 * 100:6.1f}%" if 잰값 is not None else "    없음")
                      + (f"  {딱지}" if 딱지 else "")
                      + ("  ← 화면엔 안 보임" if c.get("hidden_reason_code") else ""))
            print(f"       {json.dumps(칸, ensure_ascii=False)}")
            if d.get("reason"):
                print(f"       막힌 이유: {str(d['reason'])[:90]}")
        elif 종류 == "events":
            덧 = {k: v for k, v in d.items()
                  if k not in ("time", "kind", "sid", "event", "place", "connection")}
            print(f"{머리}  {d.get('event')}"
                  + (f" / {d.get('place')}" if d.get("place") else "")
                  + f"  {곳}")
            if 덧:
                print(f"       {json.dumps(덧, ensure_ascii=False)[:150]}")
        else:
            print(f"{머리}  {곳}")
            print(f"       {str(d.get('text'))[:200]}")
        print()

    # CSV — 가리지 않은 전체. 본인 자료이고 data/ 는 git 밖이다.
    # 펼치는 일은 `store.flatten_record` 에 맡긴다. 여기서 따로 쓰면 `export_records` 와
    # 어긋나는데, 실제로 어긋나 있었다 — 그쪽만 `cards` 목록을 못 펼쳤다.
    납작 = [{**S.flatten_record(d), "automated": S.is_automated(d)} for d in 전부]
    열 = []
    for 한줄 in 납작:
        for k in 한줄:
            if k not in 열:
                열.append(k)

    버퍼 = io.StringIO()
    w = csv.DictWriter(버퍼, fieldnames=열, extrasaction="ignore")
    w.writeheader()
    w.writerows(납작)
    경로 = 내보낼곳 / f"{앞}{종류}.csv"
    경로.write_text(버퍼.getvalue(), encoding="utf-8-sig")   # 엑셀이 한글을 읽게
    print(f"  → {경로}  ({len(열)}열 · {len(납작)}줄)\n")

print("CSV 를 Numbers 로 열려면:")
print(f"  open {내보낼곳}")

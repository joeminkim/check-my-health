"""저장된 기록을 눈으로 본다.

    python3 view_records.py            넷 다 꺼낸다
    python3 view_records.py 답         하나만

하는 일 둘.
  1. 화면에 표로 찍는다 — **IP 는 가린다.** 이 출력이 대화 기록에 남을 수 있다
  2. data/export/*.csv 로 떨어뜨린다 — 가리지 않은 전체. Numbers·엑셀로 열면 된다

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

종류들 = sys.argv[1:] or ["답", "일", "건의"]
내보낼곳 = ROOT / "data" / "export"
내보낼곳.mkdir(parents=True, exist_ok=True)

print(f"보는 곳: {어디}\n")

for 종류 in 종류들:
    줄들 = S.read_records(종류, -1)
    print(f"━━━ {종류} · {len(줄들)}줄 " + "━" * 40)
    if not 줄들:
        print("  (없다)\n")
        continue

    for i, d in enumerate(줄들, 1):
        접속 = d.get("접속") or {}
        곳 = " · ".join(x for x in [접속.get("city"), 접속.get("country")] if x) or "모름"
        머리 = f"  [{i}] {str(d.get('때'))[:19]}  {d.get('sid')}"

        if 종류 == "답":
            답 = d.get("답") or {}
            칸 = {k: v for k, v in 답.items() if k != "버린칸수"}
            print(f"{머리}  {d.get('결과')}"
                  + (f"  {float(d['확률'])*100:.1f}%" if d.get("확률") is not None else ""))
            print(f"       {곳} · {str(접속.get('user-agent', ''))[:48]}")
            # schema 2 는 확률이 맨 위가 아니라 카드마다 하나씩 있다. 숨긴 카드는
            # `확률` 에 값이 있고 `probability` 가 None — **재기는 쟀고 보여주지
            # 않았다**는 뜻이라, 그 차이를 여기서 드러낸다.
            for c in d.get("카드") or []:
                잰값 = c.get("확률", c.get("probability"))
                딱지 = (c.get("hidden_reason_code") or c.get("notice")
                       or str(c.get("reason") or "")[:52])
                print(f"       {str(c.get('card_id') or c.get('id') or '?'):6}"
                      f" {str(c.get('status', '')):11}"
                      + (f"{잰값 * 100:6.1f}%" if 잰값 is not None else "    없음")
                      + (f"  {딱지}" if 딱지 else "")
                      + ("  ← 화면엔 안 보임" if c.get("hidden_reason_code") else ""))
            print(f"       {json.dumps(칸, ensure_ascii=False)}")
            if d.get("이유"):
                print(f"       막힌 이유: {str(d['이유'])[:90]}")
        elif 종류 == "일":
            덧 = {k: v for k, v in d.items()
                  if k not in ("때", "종류", "sid", "무엇", "어디", "접속")}
            print(f"{머리}  {d.get('무엇')}"
                  + (f" / {d.get('어디')}" if d.get("어디") else "")
                  + f"  {곳}")
            if 덧:
                print(f"       {json.dumps(덧, ensure_ascii=False)[:150]}")
        else:
            print(f"{머리}  {곳}")
            print(f"       {str(d.get('글'))[:200]}")
        print()

    # CSV — 가리지 않은 전체. 본인 자료이고 data/ 는 git 밖이다.
    # 펼치는 일은 `store.flatten_record` 에 맡긴다. 여기서 따로 쓰면 `export_records` 와
    # 어긋나는데, 실제로 어긋나 있었다 — 그쪽만 `카드` 목록을 못 펼쳤다.
    납작 = [S.flatten_record(d) for d in 줄들]
    열 = []
    for 한줄 in 납작:
        for k in 한줄:
            if k not in 열:
                열.append(k)

    버퍼 = io.StringIO()
    w = csv.DictWriter(버퍼, fieldnames=열, extrasaction="ignore")
    w.writeheader()
    w.writerows(납작)
    경로 = 내보낼곳 / f"{종류}.csv"
    경로.write_text(버퍼.getvalue(), encoding="utf-8-sig")   # 엑셀이 한글을 읽게
    print(f"  → {경로}  ({len(열)}열 · {len(납작)}줄)\n")

print("CSV 를 Numbers 로 열려면:")
print(f"  open {내보낼곳}")

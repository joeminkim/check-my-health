"""앱의 사진 읽기를 가상 결과지로 채점한다. 실제 결과지는 넣지 않는다.

    python3 checks/make_photo_samples.py      그림과 정답을 만든다
    python3 eda/16_photo_extract.py           저장된 답만 채점한다 (호출 0)
    python3 eda/16_photo_extract.py --send    없는 답만 Gemini 에 보낸다 (한 번에 최대 10번)
    ... --only set_                           여러 장 묶음만
    ... --kind clean                          촬영본 대신 깨끗한 원본
    ... --dir form_samples                    data/interim 안의 다른 그림 폴더

앱의 extract() 를 그대로 부르고 네트워크만 가로챈다. 틀린 값과 빈칸을 따로 센다.
받은 답은 data/interim/photo_samples/answers/ 에 남긴다. 이름에 요청의 해시가 들어 있어
지시문이나 그림이 바뀌면 다시 보내야 한다. 거르는 규칙만 바꾸면 저장된 답으로 다시 채점한다.
실패하면 재시도하지 않고 멈춘다. 무료 횟수를 아끼기 위해서다. 결과는 docs/photo_design.md 에 있다.
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prep"))
import photo_extract

DIR = ROOT / "data/interim/photo_samples"
MAX_CALLS = 10
SETS = {"photo_samples": ("blood", "body", "body_undated", "lastyear", "basic_dated")}   # 폴더마다 묶음으로만 보내는 쪽


class NotSaved(Exception):
    """저장된 답이 없고 보내지도 않는다."""


class Gemini:
    """urlopen 자리에 들어가, 저장된 답이 있으면 그것을 주고 없을 때만 보낸다."""

    def __init__(self, send):
        self.send, self.calls = send, 0

    def __call__(self, req, timeout=None):
        digest = hashlib.sha256(req.full_url.encode() + req.data).hexdigest()[:10]
        self.path = DIR / "answers" / f"{self.name}.raw.{digest}.json"
        if not self.path.exists():
            if not self.send:
                raise NotSaved(self.name)
            if self.calls >= MAX_CALLS:
                raise SystemExit(f"한 번에 {MAX_CALLS}번까지만 보낸다")
            self.calls += 1
            start = time.time()
            try:
                with urlopen(req, timeout=timeout) as r:
                    body = json.load(r)
            except HTTPError as e:
                raise SystemExit(f"{self.name}: HTTP {e.code}, 재시도하지 않는다\n{e.read().decode()[:600]}")
            except OSError as e:
                raise SystemExit(f"{self.name}: {type(e).__name__}, 재시도하지 않는다")
            self.path.parent.mkdir(exist_ok=True)
            self.path.write_text(json.dumps({"초": round(time.time() - start, 1), "응답": body},
                                            ensure_ascii=False, indent=1))
        return io.BytesIO(json.dumps(json.loads(self.path.read_text())["응답"]).encode())


def score(got, want):
    """맞음 수, 틀린 값 {코드: (읽음, 정답)}, 빈칸 목록. 비워야 할 칸을 채운 것도 틀린 값이다."""
    optional = [k for k, v in want.items() if isinstance(v, dict)]
    want = {k: v["빈칸 허용"] if k in optional else v for k, v in want.items()}
    wrong = {k: (v, want.get(k)) for k, v in got.items() if want.get(k) != v}
    return len(got) - len(wrong), wrong, [k for k in want if k not in got and k not in optional]


def api_key():
    """환경변수, 없으면 .env.local 의 그 줄만 읽는다. 출력하지 않는다."""
    if os.getenv("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env = ROOT / ".env.local"
    m = re.search(r"^(?:export\s+)?GEMINI_API_KEY=(.+)$", env.read_text() if env.exists() else "", re.M)
    if not m or not m[1].strip(" \"'"):
        raise SystemExit("GEMINI_API_KEY 가 없다. .env.local 에 넣는다.")
    return m[1].strip().strip("\"'")


def main():
    global DIR
    p = argparse.ArgumentParser()
    p.add_argument("--send", action="store_true")
    p.add_argument("--only", default="", help="이름이 이렇게 시작하는 것만. 예: set_")
    p.add_argument("--kind", choices=["photo", "clean"], default="photo")
    p.add_argument("--dir", default=DIR.name, help="data/interim 안의 폴더. expected.json 이 있어야 한다")
    a = p.parse_args()
    DIR = DIR.parent / a.dir
    # 채점기가 틀린 값과 빈칸을 가르는지 먼저 본다.
    if score({"glu": 96, "alt": 52, "acr": 1, "ast": 4}, {"glu": 103, "alt": 52, "hb": 14, "ast": {"빈칸 허용": 48},
             "crea": {"빈칸 허용": 1}}) != (1, {"glu": (96, 103), "acr": (1, None), "ast": (4, 48)}, ["hb"]):
        raise RuntimeError("채점기가 틀렸다")
    key = api_key() if a.send else ""
    gemini = Gemini(a.send)
    n, total = 0, [0, 0, 0]
    for name, want in json.loads((DIR / "expected.json").read_text()).items():
        if not name.endswith(f"_{a.kind}.jpg") or name.removesuffix(f"_{a.kind}.jpg") in SETS.get(a.dir, ()) or not name.startswith(a.only):
            continue
        gemini.name = Path(name).stem
        try:
            with patch.object(photo_extract, "urlopen", gemini):
                got = photo_extract.extract([(DIR / name).read_bytes()], key)["values"]
        except NotSaved:
            print(f"{name:20} 답 없음")
            continue
        except (KeyError, IndexError, ValueError) as e:          # 답이 잘렸거나 모양이 다르다
            print(f"{name:20} 답을 풀지 못함 {type(e).__name__}  {gemini.path.name}")
            got = {}
        saved = json.loads(gemini.path.read_text())
        right, wrong, blank = score(got, want)
        n, total = n + 1, [x + y for x, y in zip(total, (right, len(wrong), len(blank)))]
        must = sum(not isinstance(v, dict) for v in want.values())
        tokens = saved["응답"].get("usageMetadata", {}).get("candidatesTokenCount", "?")
        print(f"{name:20} 맞음 {right} (필수 {must}) · 틀림 {wrong or 0} · 빈칸 {blank or 0}"
              f" · {saved['초']}초 · 출력 {tokens}토큰")
    sets = DIR / "expected_sets.json"
    for name, want in (json.loads(sets.read_text()) if sets.exists() else {}).items():
        if not name.startswith(a.only):
            continue
        gemini.name = f"{name}_{a.kind}"
        try:
            with patch.object(photo_extract, "urlopen", gemini):
                got = photo_extract.extract([(DIR / f"{p}_{a.kind}.jpg").read_bytes() for p in want["pages"]], key)
        except NotSaved:
            print(f"{name:20} 답 없음")
            continue
        saved = json.loads(gemini.path.read_text())
        right, wrong, blank = score(got["values"], want["values"])
        n, total = n + 1, [x + y for x, y in zip(total, (right, len(wrong), len(blank)))]
        same = all(sorted(got[k]) == want[k] for k in ("old", "undated", "conflict"))
        print(f"{name:20} {len(want['pages'])}장 · 맞음 {right} (필수 {len(want['values'])}) · 틀림 {wrong or 0}"
              f" · 빈칸 {blank or 0} · 쪽 구분 {'맞음' if same else '틀림 ' + str(got)} · {saved['초']}초"
              f" · 출력 {saved['응답'].get('usageMetadata', {}).get('candidatesTokenCount', '?')}토큰")
    print(f"\n답 {n}건 · 맞음 {total[0]} · 틀림 {total[1]} · 빈칸 {total[2]} · 이번에 보낸 횟수 {gemini.calls}")


if __name__ == "__main__":
    main()

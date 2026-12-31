"""**업로드 전에** 무엇이 올라갈지 확인한다. `vercel deploy` 보다 먼저 돌린다.

왜 빌드 때가 아니라 지금인가 — **업로드가 빌드보다 먼저다.**

    Uploading…          ← 파일이 먼저 간다
    Queued… Building…   ← 그 다음에 빌드가 돌고, 거기서 실패한다

그러므로 빌드 검산은 원자료 유출을 막지 못한다. 막는 것은 `.vercelignore`
뿐이고(Git 은 연결하지 않았다), 그것이 맞는지는 **올리기 전에** 봐야 한다.
(실제로 `.vercelignore` 는 배포에 올라가지 않으므로 빌드에서는 읽을 수도 없다 — D-061.)

    python3 checks/check_bundle.py        # vercel deploy 전에
"""
import sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

ok = bad = 0
def chk(label, cond, note=""):
    global ok, bad
    ok, bad = (ok + 1, bad) if cond else (ok, bad + 1)
    print(f"  {'✅' if cond else '❌'} {label} {note}")


vi = ROOT / ".vercelignore"
chk(".vercelignore 가 있다", vi.exists())
줄 = [l.split("#")[0].strip() for l in vi.read_text().splitlines()] if vi.exists() else []
줄 = [l for l in 줄 if l]
chk("허용 목록 방식이다 (먼저 전부 막는다)", 줄[:1] == ["/*"], f"({줄[:1]})")
허용 = [l[1:] for l in 줄 if l.startswith("!")]
chk("허용 목록에 data 가 없다", not any(a.split("/")[0] == "data" for a in 허용), f"({허용})")

def files_to_upload():
    """**git 에게 묻는다. 의미론을 재구현하지 않는다.**

    처음에는 손으로 판정했다 — `rel == a or rel.startswith(a + "/")`. 그것이
    **거짓 통과**를 줬다. `/*` 가 `models` 폴더를 막은 상태에서
    `!models/dm_risk_v1.onnx` 를 적으면 그 줄은 **평가되지 않는다** — gitignore 는
    막힌 폴더 안을 들여다보지 않는다. 손 판정에는 그 규칙이 없어서 "보내야 할
    파일은 전부 올라간다 ✅" 라고 했고, 실제 배포에서는 **모델 파일 둘이 빠졌다.**

    `.vercelignore` 는 gitignore 문법을 따른다. 그러니 **git 이 정답을 안다.**
    임시 폴더에 파일 트리를 빈 파일로 흉내 내고 판정을 맡긴다 — 읽기만 한다.
    (CLI 의 `Found N files in the specified directory` 와 수가 맞는지로 확인했다.)
    """
    import subprocess, tempfile, shutil
    # `.git` 은 worktree 에서는 폴더가 아니라 **파일**이다. 빈 `.git` 파일을 임시
    # 폴더에 흉내 내면 그 안의 `git init` 이 128 로 죽는다.
    files = [str(f.relative_to(ROOT)) for f in ROOT.rglob("*")
             if f.is_file() and f.relative_to(ROOT).parts[0] != ".git"]
    d = pathlib.Path(tempfile.mkdtemp())
    try:
        for rel in files:
            t = d / rel; t.parent.mkdir(parents=True, exist_ok=True); t.touch()
        (d / ".gitignore").write_text((ROOT / ".vercelignore").read_text())
        subprocess.run(["git", "init", "-q"], cwd=d, check=True)
        out = subprocess.run(["git", "status", "--porcelain", "-uall"],
                             cwd=d, capture_output=True, text=True).stdout
    finally:
        shutil.rmtree(d)
    return sorted(l[3:].strip('"') for l in out.splitlines()
                  if l.startswith("??") and not l.endswith(".gitignore")), len(files)

올라감, 전체 = files_to_upload()

새는것 = [f for f in 올라감 if f.startswith("data/")]
chk("data/ 의 어떤 파일도 올라가지 않는다", not 새는것,
    f"({len(새는것)}개 새어나간다: {새는것[:2]})" if 새는것 else
    f"(전체 {전체}개 중 {len(올라감)}개만 올라간다)")

# **원자료를 읽는 코드도 보내지 않는다.** import 를 함수 안으로 옮긴 것(D-056)에
# 더해, 파일 자체를 안 보내면 보장이 구조가 된다 — 읽는 코드가 없으면 읽을 수 없다.
chk("prep/data.py 를 보내지 않는다", "prep/data.py" not in 올라감)
chk("컴파일 캐시(.pyc)를 보내지 않는다", not [f for f in 올라감 if f.endswith(".pyc")],
    f"({[f for f in 올라감 if f.endswith('.pyc')][:2]})" if any(f.endswith('.pyc') for f in 올라감) else "")

# **올라갈 파일 목록은 이것과 정확히 같아야 한다.** 포함 관계가 아니라 같음이다.
# 처음에는 "보내야 할 것이 전부 있나" 만 봤다. 그것은 **한쪽 방향만 보는 검산**이다 —
# public/ 이나 prep/ 에 파일이 하나 생기면 올라가는 수가 늘어도 통과한다.
# 새 CSS·JS 를 추가할 때는 이 목록에도 같이 적는다. 적는 것을 잊으면 검산이 막는다.
보낼것 = {"prep/photo_input.py", "prep/photo_extract.py", "public/photo.html",
          "models/photo_hba1c_v1.onnx", "models/photo_uric_v1.onnx", "models/photo_acr_v1.onnx",
          "api/index.py", "prep/app_input.py", "prep/model.py", "prep/features.py",
          "prep/store.py",
          "models/dm_risk_v1.onnx", "models/dm_risk_v1.json",
          "models/lipid_risk_v1.onnx", "models/lipid_risk_v1.json",
          "models/uric_risk_v1.onnx", "models/uric_risk_v1.json", "pyproject.toml",
          "public/index.html", "public/og.png",   # og.png — 링크 미리보기 그림
          ".python-version", "checks/check_deploy.py"}

못가는것 = sorted(보낼것 - set(올라감))
chk("보내야 할 파일은 전부 올라간다", not 못가는것, f"(빠진 것 {못가는것})" if 못가는것 else
    f"({len(보낼것)}개 전부)")

예상밖 = sorted(set(올라감) - 보낼것)
chk("목록에 없는 파일은 올라가지 않는다", not 예상밖,
    f"({len(예상밖)}개 예상 밖: {예상밖[:3]})" if 예상밖 else f"({len(올라감)}개 전부 목록에 있다)")

print(f"\n{ok}/{ok + bad} 통과")
sys.exit(1 if bad else 0)

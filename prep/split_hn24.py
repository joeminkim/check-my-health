"""2024년 조사구를 층(kstrata)마다 절반씩 test / 학습으로 나눈다. **한 번만 돌린다.**

규칙은 docs/test_set_policy.md "설계 변경 — 2024년 조사구 절반" 절에 돌리기 전에 적었다.
여기서 규칙을 바꾸면 안 된다 — 바꾸려면 문서부터 고치고, 이미 뽑았다면 다시 뽑지 않는다.

읽는 것
  kstrata, psu 두 열만 남긴다. pd.read_sas 는 모든 열을 메모리에서 해독하지만
  두 열 밖은 바로 버리고 어디에도 내보내지 않는다.

내보내는 것
  data/interim/hn24_split.csv (git 밖 — 이용 서약상 재배포 불가)
  화면: 층·조사구·행 수와 목록 파일의 SHA-256 (정책 문서에 적는다)

실행: python_modeling 폴더에서 python3 prep/split_hn24.py
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = "data/raw/hn24_all.sas7bdat"
OUT = Path("data/interim/hn24_split.csv")
SEED = 0

if OUT.exists():
    sys.exit(f"{OUT} 가 이미 있다. 다시 뽑지 않는다 (docs/test_set_policy.md).")

# 1. 두 열만 남긴다
parts = []
with pd.read_sas(SRC, format="sas7bdat", chunksize=2000) as rdr:
    for t in rdr:
        t.columns = [c.lower() for c in t.columns]
        parts.append(t[["kstrata", "psu"]].copy())
d = pd.concat(parts, ignore_index=True)
del parts
d["psu"] = d.psu.map(lambda v: v.decode("ascii") if isinstance(v, bytes) else str(v))
d["kstrata"] = d.kstrata.astype(int)

# 조사구 하나가 층 두 개에 걸쳐 있으면 층별로 나눌 수 없다
k_per_psu = d.groupby("psu").kstrata.nunique()
if (k_per_psu != 1).any():
    sys.exit(f"층이 둘 이상인 조사구: {list(k_per_psu[k_per_psu != 1].index)}")

# 2–5. 층 오름차순, 조사구 오름차순 → 생성기 하나로 층마다 섞기 → 앞쪽 절반이 test
rng = np.random.default_rng(SEED)
rows, extra_to_test = [], True
for k in sorted(d.kstrata.unique()):
    psus = sorted(d.loc[d.kstrata == k, "psu"].unique())
    order = [psus[i] for i in rng.permutation(len(psus))]
    n_test = len(psus) // 2
    if len(psus) % 2:
        n_test += extra_to_test
        extra_to_test = not extra_to_test
    rows += [(int(k), p, "test" if i < n_test else "train") for i, p in enumerate(order)]
s = pd.DataFrame(rows, columns=["kstrata", "psu", "side"])

# 나눈 뒤 확인 (정책 문서 "확인한다" 칸만)
per_k = s.groupby(["kstrata", "side"]).size().unstack(fill_value=0)
problems = []
if (abs(per_k["test"] - per_k["train"]) > 1).any():
    problems.append("층 안에서 test·학습 조사구 수 차이가 1 을 넘는다")
if s.psu.duplicated().any() or set(s.psu) != set(d.psu):
    problems.append("조사구가 빠졌거나 두 번 들어갔다")
if problems:
    sys.exit("\n".join(problems))

with OUT.open("x") as f:                  # "x": 이미 있으면 덮어쓰지 않고 실패
    s.to_csv(f, index=False)
sha = hashlib.sha256(OUT.read_bytes()).hexdigest()

side_rows = d.psu.map(s.set_index("psu").side).value_counts()
print(f"층 {len(per_k)}개 · 조사구 {len(s)}개 "
      f"(test {int((s.side == 'test').sum())} · 학습 {int((s.side == 'train').sum())})")
print(f"층당 조사구 수: 최소 {per_k.sum(axis=1).min()} · 최대 {per_k.sum(axis=1).max()}")
print(f"홀수 층 {int((per_k.sum(axis=1) % 2).sum())}개")
print(f"행 수 (전 연령, 대상자 판정 전): 전체 {len(d):,} · "
      f"test {side_rows.get('test', 0):,} · 학습 {side_rows.get('train', 0):,}")
print(f"{OUT}  SHA-256 {sha}")

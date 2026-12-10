"""검산: 코드북 csv ↔ IV장 원문 정리본 md. 변수마다 유형·설명·코드·뜻이 md 표 행에 있는지, md의 코드가 csv에 모두 있는지 양방향으로 본다.
실행: python_modeling 폴더에서 python checks/check_codebook_vs_md.py
2026-12-08 기준 예상 출력 (모두 원인 확인됨):
- ainc·ID_F·ID_M var_type, BS5_4 뜻: md의 '\*' 이스케이프 차이
- DW_* 제지방량·골량: 같은 변수가 두 쪽(설명 표, 변수 표)에 나와 비교 대상 쪽이 다름
- N_* '4-2-1 … 참조': 같은 변수가 4-2-1과 4-2-2 두 절에 나옴
- 'md 변수 중 csv에 없는 것': csv는 범위 변수명을 개별 변수로 펼쳤고, Bodyfat… 등은 영어 설명 칸이 변수명처럼 잡힌 것
- 'md에만 있는 코드: 0' 이 유지되어야 함
"""
import re, pandas as pd
cb = pd.read_csv('docs/knhanes_codebook_ch4.csv', dtype=str, keep_default_na=False)
md = open('docs/knhanes_guide_ch4_변수설명서_원문.md').read()
pages = {int(m[1]): m[2] for m in re.finditer(r'PDF p\.(\d+) -->(.*?)(?=<!-- 본문 p\.|\Z)', md, re.S)}
norm = lambda s: re.sub(r'\s+|<br>|\*\*', '', s)
rows_by_var = {}
for p, body in pages.items():
    for line in body.splitlines():
        if not line.startswith('|'): continue
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) >= 4:
            for k in range(min(3, len(cells))):   # 변수명 칸: 문항번호 칸이 있으면 한 칸 밀림
                if re.fullmatch(r'[A-Za-z][A-Za-z0-9_~ ]*', cells[k]) and not re.fullmatch(r'N|C|N\(\S*', cells[k]):
                    rows_by_var.setdefault(norm(cells[k]), []).append((p, cells)); break
probs = []
for var, g in cb.groupby('var', sort=False):
    hits = rows_by_var.get(norm(var))
    if not hits:
        probs.append((var, 'md 표 행 없음', '')); continue
    pdfp = int(g.pdf_page.iloc[0])
    same_page = [h for h in hits if h[0] == pdfp] or hits
    text = norm(' '.join(' '.join(c) for _, c in same_page))
    if pdfp not in [h[0] for h in hits]: probs.append((var, f'쪽 불일치 csv {pdfp} md {[h[0] for h in hits]}', ''))
    t = g.var_type.iloc[0]
    if norm(t) not in text: probs.append((var, 'var_type', t))
    for _, r in g.iterrows():
        for fld in ('code', 'meaning'):
            v = norm(r[fld])
            if v and v not in text: probs.append((var, fld, r[fld][:60]))
        lab = norm(r['label'])
        if lab and lab[:15] not in text: probs.append((var, 'label', r['label'][:60]))
probs = pd.DataFrame(probs, columns=['var', 'field', 'value']).drop_duplicates()
print('csv vars', cb['var'].nunique(), ' problems', len(probs))
print(probs.to_string(index=False))
md_vars = {v for v in rows_by_var if re.fullmatch(r'[A-Za-z][A-Za-z0-9_~]*', v)}
print('md 변수 중 csv에 없는 것:', sorted(md_vars - {norm(v) for v in cb['var']})[:50])

# 역방향: md 변수 행의 '내용' 칸에 있는 코드(“숫자. 뜻”)가 csv에 모두 있는가
cbk = {}
for _, r in cb.iterrows(): cbk.setdefault(norm(r['var']), set()).add(norm(r['code']))
rev = []
for v, hits in rows_by_var.items():
    if v not in cbk: continue
    for p, cells in hits:
        for code in re.findall(r'(?:^|<br>)\s*(-?[\d.,]+)\.\s', cells[-1]):
            if norm(code) not in cbk[v]: rev.append((v, p, code))
print('md에만 있는 코드:', len(rev)); print(rev[:40])

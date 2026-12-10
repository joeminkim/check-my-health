"""검산: PDF 텍스트 층 ↔ 원문 정리본 md(I–IV장). 쪽마다 한글·영문·숫자 개수를 비교해 md에서 빠진 글자를 찾는다.
텍스트 층은 표의 칸 위치와 수식을 담지 못하므로, 그 부분은 이미지 대조가 필요하다(docs/knhanes_확인사항.md).
실행: python_modeling 폴더에서 python checks/check_pdf_text_vs_md.py
2026-12-08 기준 예상 출력 (모두 원인 확인됨, 빠진 내용 없음):
- 103·104쪽 '수위': 소득 기준표 머리글 '분위수'가 원문에는 두 번, md에는 한 번
- 188–190쪽: 표가 쪽 경계를 넘어가 옆 쪽에 적힘. 묶어서 보면 차이 0
- 219쪽: 단어 개수는 같음(Z-score 등). 글자 집계 방식에서 생기는 차이
이 밖의 쪽이 새로 나오면 확인할 것.
"""
import re, collections, unicodedata
txt = open('data/interim/knhanes_guide_pages.txt').read()
pdf = {int(m.group(1)): m.group(2) for m in re.finditer(r'<<<PDF_PAGE (\d+)>>>\n(.*?)(?=<<<PDF_PAGE|\Z)', txt, re.S)}
md = {}
for f in ['docs/knhanes_guide_ch1-2_원문.md','docs/knhanes_guide_ch3_원시자료구성_원문.md','docs/knhanes_guide_ch4_변수설명서_원문.md']:
    s = open(f).read()
    for m in re.finditer(r'<!-- 본문 p\.\S+ / PDF p\.(\d+) -->(.*?)(?=<!-- 본문 p\.|\Z)', s, re.S):
        md[int(m.group(1))] = md.get(int(m.group(1)), '') + m.group(2)
def chars(s):
    s = unicodedata.normalize('NFKC', s)          # ①→1, ⑳→20, 전각→반각
    s = re.sub(r'<[^>]+>', ' ', s)                # html 태그
    return collections.Counter(c for c in s if re.match(r'[가-힣A-Za-z0-9]', c))
rows = []
for p in sorted(pdf):
    if p < 9 or p > 244: continue
    body = re.sub(r'국민건강영양조사\s*제9기\s*\(2022-2024\)\s*원시자료\s*이용지침서', ' ', pdf[p])
    body = re.sub(r'(?m)^\s*\d{1,3}\s*$', ' ', body)   # 쪽 번호 줄
    if 59 <= p <= 98:   # III장 표 머리글(기수·연도)은 정리본에서 표 머리로 한 번만 씀
        body = re.sub(r'제\d기|\((19|20)\d\d(-\s*\d{0,4})?\)|\b(19|20)\d\d\)|\b(19|20)\d\d-', ' ', body)
    a, b = chars(body), chars(md.get(p, ''))
    miss, extra = a - b, b - a
    rows.append((p, sum(a.values()), sum(miss.values()), sum(extra.values()), ''.join(sorted(miss.elements()))[:60], ''.join(sorted(extra.elements()))[:60]))
print('pages without md:', [p for p in range(9,245) if p not in md])
for r in rows:
    if r[2] > 0:
        print(r)
print('pages checked', len(rows), ' total pdf chars', sum(r[1] for r in rows), ' missing', sum(r[2] for r in rows), ' extra', sum(r[3] for r in rows))

def strip(p):
    body = re.sub(r'국민건강영양조사\s*제9기\s*\(2022-2024\)\s*원시자료\s*이용지침서', ' ', pdf[p])
    return re.sub(r'(?m)^\s*\d{1,3}\s*$', ' ', body)
for grp in [(103,104),(187,188,189,190,191),(218,219,220)]:
    a = chars(''.join(strip(p) for p in grp)); b = chars(''.join(md.get(p,'') for p in grp))
    print(grp, 'missing:', ''.join(sorted((a-b).elements())))

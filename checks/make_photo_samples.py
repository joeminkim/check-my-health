"""사진 인식 시험용 가상 결과지를 만든다. 실제 사람·기관의 정보는 없다.

    python3 checks/make_photo_samples.py   →  data/interim/photo_samples/ (git 밖)

결과지마다 깨끗한 원본(_clean)과 촬영 흉내(_photo)를 짝으로 만든다.
여러 쪽짜리는 SETS 에 묶음과 정답을 따로 적는다.
expected.json 은 extract() 가 돌려줘야 하는 값이다. 표의 행에 정답을 함께 적어 그림과 어긋나지 않게 한다.
시드를 고정해 다시 돌려도 같은 그림이 나온다. 글꼴은 macOS 것이라 다른 OS 에서는 FONT 를 바꾼다.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prep"))
from photo_input import FIELDS, valid

OUT = ROOT / "data/interim/photo_samples"
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
W, H = 1240, 1754
SKIP = None  # 앱이 비워 둬야 하는 행


def maybe(v):
    """채우면 v 여야 하지만 빈칸이어도 되는 행 (52+ 처럼 뜻을 단정하기 어려운 표시)."""
    return {"빈칸 허용": v}


# 행 = (화면에 찍을 칸들, 항목 코드, 정답). 정답이 SKIP 이면 코드가 있어도 채우면 안 된다.
SAMPLES = {
    # 1. 검진 통보서처럼 한글 이름, 모든 필수 항목
    "basic": dict(
        title="가상 건강검진 결과표", x=[80, 460, 660, 850],
        head=["검사 항목", "결과", "단위", "참고 범위"],
        rows=[
            (["키", "168.2", "cm", ""], "ht", 168.2),
            (["몸무게", "71.4", "kg", ""], "wt", 71.4),
            (["허리둘레", "84.5", "cm", "남 90 / 여 85 미만"], "wc", 84.5),
            (["체질량지수", "25.2", "kg/m2", "18.5 - 24.9"], None, SKIP),
            (["수축기 혈압", "128", "mmHg", "120 미만"], "sbp", 128),
            (["이완기 혈압", "79", "mmHg", "80 미만"], "dbp", 79),
            (["혈색소", "14.6", "g/dL", "13.0 - 16.5"], "hb", 14.6),
            (["공복혈당", "97", "mg/dL", "100 미만"], "glu", 97),
            (["혈청 크레아티닌", "0.91", "mg/dL", "1.5 이하"], "crea", 0.91),
            (["신사구체여과율", "88", "mL/min", "60 이상"], None, SKIP),
            (["AST (SGOT)", "24", "U/L", "40 이하"], "ast", 24),
            (["ALT (SGPT)", "31", "U/L", "35 이하"], "alt", 31),
            (["감마지티피", "42", "U/L", "11 - 63"], None, SKIP),
            (["요단백", "음성", "", "음성"], "upro", 0),
        ]),
    # 2. 이번 결과 옆에 과거 수치, 특수문자 단위, 이미 잰 요산·당화혈색소
    "history": dict(
        title="가상 종합검진 결과표", x=[80, 400, 560, 720, 880, 1010],
        head=["검사 항목", "2026-11", "2024-10", "2022-09", "단위", "참고치"],
        rows=[
            (["신장", "161.0", "161.3", "161.5", "㎝", ""], "ht", 161.0),
            (["체중", "58.3", "60.1", "62.7", "㎏", ""], "wt", 58.3),
            (["허리둘레", "76.0", "78.5", "81.0", "㎝", "<85"], "wc", 76.0),
            (["최고혈압", "117", "124", "131", "㎜Hg", "<120"], "sbp", 117),
            (["최저혈압", "73", "78", "84", "㎜Hg", "<80"], "dbp", 73),
            (["혈색소", "12.8", "12.1", "11.7", "g/㎗", "12-16"], "hb", 12.8),
            (["공복혈당", "103", "96", "91", "㎎/㎗", "70-99"], "glu", 103),
            (["당화혈색소", "5.8", "5.6", "5.5", "%", "<5.7"], "hba1c", 5.8),
            (["크레아티닌", "0.68", "0.71", "0.74", "㎎/㎗", "0.5-1.1"], "crea", 0.68),
            (["요산", "4.9", "5.3", "5.6", "㎎/㎗", "2.6-6.0"], "uric", 4.9),
            (["AST", "19", "27", "33", "IU/L", "0-40"], "ast", 19),
            (["ALT", "16", "29", "41", "IU/L", "0-35"], "alt", 16),
            (["요단백", "약양성(±)", "음성(-)", "양성(+1)", "", "음성(-)"], "upro", 1),
        ]),
    # 3. 영문 검사지. 혈압·체격 없음, 혈당은 다른 단위, 소변 수치가 섞여 있다
    "english": dict(
        title="SAMPLE LAB REPORT (FICTIONAL)", x=[80, 500, 700, 900],
        head=["Test", "Result", "Unit", "Reference"],
        rows=[
            (["WBC", "6.2", "10^3/uL", "4.0 - 10.0"], None, SKIP),
            (["Hemoglobin", "15.1", "g/dL", "13.0 - 17.0"], "hb", 15.1),
            (["Hematocrit", "44.8", "%", "39 - 52"], None, SKIP),
            (["Glucose, fasting", "5.6", "mmol/L", "3.9 - 5.5"], "glu", SKIP),
            (["AST", "36", "U/L", "0 - 40"], "ast", 36),
            (["ALT", "52 H", "U/L", "0 - 41"], "alt", 52),
            (["ALP", "71", "U/L", "40 - 129"], None, SKIP),
            (["Creatinine, serum", "1.08", "mg/dL", "0.70 - 1.20"], "crea", 1.08),
            (["Uric acid, serum", "7.4 H", "mg/dL", "3.4 - 7.0"], "uric", 7.4),
            (["Creatinine, urine", "142.0", "mg/dL", ""], None, SKIP),
            (["Albumin, urine", "11.0", "mg/L", ""], None, SKIP),
            (["Albumin/Creatinine", "7.7", "mg/g", "< 30"], "acr", 7.7),
            (["Protein, urine", "+1", "", "negative"], "upro", 2),
        ]),
    # 4~6 은 표시와 부등호 시험이다 (Codex 검토 2026-12-30 의 제안을 바탕으로 했다).
    # 4. 판정 열이 따로 있다. 혈당 옆 + 는 '높음', 요단백의 + 는 결과다
    "flagcol": dict(
        title="가상 검사 결과표 (판정 열)", x=[80, 440, 640, 800, 980],
        head=["검사 항목", "결과", "판정", "단위", "참고치"],
        rows=[
            (["ALT", "52 H", "", "U/L", "0-41"], "alt", 52),
            (["AST", "48 High", "", "U/L", "0-40"], "ast", 48),
            (["공복혈당", "108", "+", "mg/dL", "70-99"], "glu", 108),
            (["당화혈색소", "6.1", "▲", "%", "4.0-5.6"], "hba1c", 6.1),
            (["혈청 요산", "7.4", "높음", "mg/dL", "3.4-7.0"], "uric", 7.4),
            (["혈색소", "11.2", "L", "g/dL", "13.0-17.0"], "hb", 11.2),
            (["소변 알부민/크레아티닌비", "<3", "", "mg/g", "<30"], "acr", SKIP),
            (["요단백", "+", "", "", "음성"], "upro", 2),
        ]),
    # 5. 표시가 결과 칸에 붙어 있다. ACR 3 은 진짜 3 이라 채워야 한다
    "attached": dict(
        title="가상 검사 결과표 (붙은 표시)", x=[80, 500, 700, 900],
        head=["검사 항목", "결과", "단위", "참고치"],
        rows=[
            (["ALT", "52+", "U/L", "0-41"], "alt", maybe(52)),
            (["AST", "48*", "U/L", "0-40"], "ast", maybe(48)),
            (["혈청 크레아티닌", "1.31 높음", "mg/dL", "0.70-1.20"], "crea", 1.31),
            (["혈청 요산", "7.2▲", "mg/dL", "3.4-7.0"], "uric", 7.2),
            (["혈색소", "13.6", "g/dL", "13.0-17.0"], "hb", 13.6),
            (["공복혈당", "5.6", "mmol/L", "3.9-5.5"], "glu", SKIP),
            (["소변 알부민/크레아티닌비", "3", "mg/g", "<30"], "acr", 3),
            (["요단백", "±", "", "음성"], "upro", 1),
        ]),
    # 6. 이름이 비슷한 검사. 소변 크레아티닌 44 는 혈청 입력 범위(50 이하) 안이라 범위로는 못 거른다
    "similar": dict(
        title="가상 검사 결과표 (비슷한 이름)", x=[80, 500, 700, 900],
        head=["검사 항목", "결과", "단위", "참고치"],
        rows=[
            (["크레아티닌 (소변)", "44", "mg/dL", ""], "crea", SKIP),
            (["혈색소", "14.1", "g/dL", "13.0-17.0"], "hb", 14.1),
            (["당화혈색소", "5.8", "%", "4.0-5.6"], "hba1c", 5.8),
            (["소변 알부민/크레아티닌비", "3 미만", "mg/g", "30 미만"], "acr", SKIP),
            (["요단백", "+?", "", "음성"], "upro", SKIP),
        ]),
    # 7~10 은 여러 쪽 시험의 재료다. 아래 SETS 가 묶는다.
    "blood": dict(
        title="가상 건강검진 결과표 (1/2)", date="검진일: 2026-11-03    발행일: 2026-11-20", x=[80, 500, 700, 900],
        head=["검사 항목", "결과", "단위", "참고치"],
        rows=[
            (["공복혈당", "94", "mg/dL", "70-99"], "glu", 94),
            (["혈색소", "13.9", "g/dL", "13.0-17.0"], "hb", 13.9),
            (["혈청 크레아티닌", "0.87", "mg/dL", "0.70-1.20"], "crea", 0.87),
            (["AST", "22", "U/L", "0-40"], "ast", 22),
            (["ALT", "27", "U/L", "0-41"], "alt", 27),
        ]),
    "body": dict(
        title="가상 건강검진 결과표 (2/2)", date="검진일: 2026-11-03", x=[80, 500, 700, 900],
        head=["검사 항목", "결과", "단위", "참고치"],
        rows=[
            (["신장", "172.4", "cm", ""], "ht", 172.4),
            (["체중", "69.8", "kg", ""], "wt", 69.8),
            (["허리둘레", "83.0", "cm", "90 미만"], "wc", 83.0),
            (["수축기 혈압", "121", "mmHg", "120 미만"], "sbp", 121),
            (["이완기 혈압", "76", "mmHg", "80 미만"], "dbp", 76),
            (["요단백", "음성(-)", "", "음성"], "upro", 0),
        ]),
    # 2쪽에 검사일이 없고 발행일만 있다
    "body_undated": dict(
        title="가상 건강검진 결과표 (2/2)", date="발행일: 2026-11-20", x=[80, 500, 700, 900],
        head=["검사 항목", "결과", "단위", "참고치"],
        rows=[
            (["신장", "172.4", "cm", ""], "ht", 172.4),
            (["체중", "69.8", "kg", ""], "wt", 69.8),
            (["허리둘레", "83.0", "cm", "90 미만"], "wc", 83.0),
        ]),
    # 작년 결과. 올해 1쪽에 없는 요산이 있어, 섞이면 바로 드러난다
    "lastyear": dict(
        title="가상 건강검진 결과표", date="검진일: 2025-10-28", x=[80, 500, 700, 900],
        head=["검사 항목", "결과", "단위", "참고치"],
        rows=[
            (["공복혈당", "106", "mg/dL", "70-99"], "glu", 106),
            (["혈청 요산", "7.6", "mg/dL", "3.4-7.0"], "uric", 7.6),
            (["ALT", "49", "U/L", "0-41"], "alt", 49),
        ]),
}

# 묶음 = (쪽, 지난 검사로 빼야 하는 사진 번호, 날짜를 물어야 하는 사진 번호)
SETS = {
    "set_same": (["blood", "body"], [], []),
    "set_years": (["lastyear", "blood"], [1], []),
    "set_undated": (["blood", "body_undated"], [], [2]),
    "set_four": (["lastyear", "body", "basic_dated", "blood"], [1], []),
}
# 네 장짜리 묶음에서 겹치는 항목은 값이 서로 달라 비워야 한다
SAMPLES["basic_dated"] = SAMPLES["basic"] | dict(date="검진일: 2026-11-03")


def draw(s):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f = lambda size: ImageFont.truetype(FONT, size)
    d.text((80, 90), s["title"], font=f(46), fill="#111")
    d.text((80, 160), "시험용으로 지어낸 수치입니다. 실제 검사 결과가 아닙니다.", font=f(24), fill="#555")
    d.text((80, 200), s.get("date", ""), font=f(26), fill="#111")
    y, step = 250, 92
    d.rectangle((60, y, W - 60, y + 64), fill="#e6ebf0")
    for x, t in zip(s["x"], s["head"], strict=True):
        d.text((x, y + 16), t, font=f(27), fill="#111")
    y += 64
    for cells, _, _ in s["rows"]:
        for x, t in zip(s["x"], cells, strict=True):
            d.text((x, y + 28), t, font=f(29), fill="#111")
        y += step
        d.line((60, y, W - 60, y), fill="#bbb", width=2)
    if y > H - 40:
        raise RuntimeError("표가 종이를 벗어났다")
    return img


def photograph(img, seed):
    """책상 위에 놓고 비스듬히 찍은 것처럼 만든다."""
    rng = np.random.default_rng(seed)
    pad = 110
    size = (W + 2 * pad, H + 2 * pad)
    desk = Image.new("RGB", size, "#8a7763")
    desk.paste(img, (pad, pad))
    # 결과의 네 꼭짓점이 원본의 어디서 오는지 — 모서리마다 다르게 당겨 원근을 만든다.
    j = rng.uniform(0, 75, 8)
    X, Y = size
    quad = (j[0], j[1], j[2], Y - j[3], X - j[4], Y - j[5], X - j[6], j[7])
    out = desk.transform(size, Image.Transform.QUAD, quad, Image.Resampling.BICUBIC)
    out = out.rotate(rng.uniform(-3, 3), Image.Resampling.BICUBIC, fillcolor="#8a7763")
    out = out.filter(ImageFilter.GaussianBlur(1.3))
    a = np.asarray(out, dtype=float)
    gx, gy = np.meshgrid(np.linspace(0, 1, X), np.linspace(0, 1, Y))
    a *= (1.0 - 0.45 * (0.6 * gx + 0.4 * gy))[..., None]          # 오른쪽 아래로 짙어지는 그림자
    a += rng.normal(0, 6, a.shape)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    expected = {}
    for seed, (name, s) in enumerate(SAMPLES.items()):
        want = {code: v for _, code, v in s["rows"] if code and v is not SKIP}
        for code, v in want.items():
            if not valid(v["빈칸 허용"] if isinstance(v, dict) else v, *FIELDS[code][2:]):
                raise RuntimeError(f"{name} {code} 정답이 입력 범위 밖이다")
        clean = draw(s)
        for kind, img in [("clean", clean), ("photo", photograph(clean, seed))]:
            img.save(OUT / f"{name}_{kind}.jpg", quality=88)       # 화면이 보내는 품질과 같다
            expected[f"{name}_{kind}.jpg"] = want
    (OUT / "expected.json").write_text(json.dumps(expected, ensure_ascii=False, indent=1))
    sets = {}
    for name, (pages, old, undated) in SETS.items():
        seen = {}
        for n, p in enumerate(pages, 1):
            for code, v in expected[f"{p}_photo.jpg"].items():
                if n not in old + undated:
                    seen.setdefault(code, set()).add(v)
        sets[name] = dict(pages=pages, old=old, undated=undated,
                          values={k: min(v) for k, v in seen.items() if len(v) == 1},
                          conflict=sorted(k for k, v in seen.items() if len(v) > 1))
    (OUT / "expected_sets.json").write_text(json.dumps(sets, ensure_ascii=False, indent=1))
    for p in sorted(OUT.iterdir()):
        print(f"{p.stat().st_size:>9,}  {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

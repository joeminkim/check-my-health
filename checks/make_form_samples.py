"""공개 양식의 배치를 참고한 가상 검진 결과지 6종을 만든다.

    python3 checks/make_form_samples.py

data/interim/form_samples/에 clean, photo, expected.json을 쓴다.
정답은 현재 검사에서 종이가 뜻하는 값이다. 예를 들어 키·몸무게 한 칸은
두 값이고, '<3'은 정확한 실측값이 아니다. 사진 추출기를 실행하지 않는다.
"""
import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from re import split

from PIL import Image, ImageDraw, ImageFont

from make_photo_samples import FONT, H, SKIP, W, maybe, photograph
from photo_input import FIELDS, valid

OUT = Path(__file__).resolve().parents[1] / "data/interim/form_samples"
NOTICE = "시험용 가상 결과지 · 실제 검사 결과가 아님"
NAME = "홍길동(가상)"
CENTER = "가상검진센터"
DATE = "2026-11-18"
INK = "#202428"
GRAY = "#56616a"
RED = "#a12136"

# national과 blood는 같은 수검자의 같은 날 검사다.
EXAM_AGE = 44
EXAM_LABS = dict(hb=15.1, glu=94, total=186, hdl=63, tg=95, ast=23, alt=27,
                 ggt=32, crea=0.93, upro=0)
EXAM_LABS["ldl"] = round(EXAM_LABS["total"] - EXAM_LABS["hdl"] - EXAM_LABS["tg"] / 5)
# CKD-EPI 2021, 남성이고 혈청 Cr이 0.9 mg/dL를 넘는 경우.
EXAM_LABS["egfr"] = round(142 * (EXAM_LABS["crea"] / 0.9)**-1.2 * 0.9938**EXAM_AGE)


@lru_cache(maxsize=None)
def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=6 if bold else 0)


class Page:
    def __init__(self, size=(W, H), line="#9a9fa3"):
        self.image = Image.new("RGB", size, "white")
        self.draw = ImageDraw.Draw(self.image)
        self.line = line
        self.expected = {}

    def value(self, measured, code=None, *, display=None, canonical=SKIP, optional=False):
        """Draw and score from the same reading, with explicit categorical or unit conversions."""
        if code and (canonical is not SKIP or isinstance(measured, (int, float))):
            answer = measured if canonical is SKIP else canonical
            if code in self.expected or not valid(answer, *FIELDS[code][2:]):
                raise ValueError(f"{code}: {answer}")
            self.expected[code] = maybe(answer) if optional else answer
        return str(measured) if display is None else display.format(measured)

    def cell(self, rect, text="", *, outline=False, fill=None, size=23, align="left",
             bold=False, color=INK):
        x0, y0, x1, y1 = rect
        if not (0 <= x0 < x1 < self.image.width and 0 <= y0 < y1 < self.image.height):
            raise ValueError(f"종이를 벗어난 칸: {rect}, {text!r}")
        if fill or outline:
            self.draw.rectangle(rect, fill=fill, outline=self.line if outline else None)
        if not text:
            return
        face = font(size, bold)
        if "☑" in text or "□" in text:
            self.checkbox_text(rect, text, face, align, color)
            return
        bounds = self.draw.multiline_textbbox((0, 0), text, font=face, spacing=4, align=align)
        left, top, right, bottom = bounds
        width, height = right - left, bottom - top
        if width > x1 - x0 - 12 or height > y1 - y0 - 6:
            raise ValueError(f"칸에 들어가지 않는 글자: {rect}, {text!r}, {width}×{height}")
        x = x0 + 6 if align == "left" else (x0 + x1 - width) / 2
        y = (y0 + y1 - height) / 2
        self.draw.multiline_text((x - left, y - top), text, font=face, fill=color,
                                 spacing=4, align=align)

    def checkbox_text(self, rect, text, face, align, color):
        x0, y0, x1, y1 = rect
        box = round(face.size * 0.61)
        line_height = face.size + 2
        lines = text.split("\n")
        if len(lines) * line_height > y1 - y0 - 4:
            raise ValueError(f"체크 상자 줄이 칸을 벗어남: {rect}, {text!r}")
        cy = (y0 + y1 - (len(lines) - 1) * line_height) / 2
        for line in lines:
            parts = split(r"([□☑])", line)
            widths = [box + 2 if part in ("□", "☑") else face.getlength(part) for part in parts]
            width = sum(widths)
            if width > x1 - x0 - 10:
                raise ValueError(f"체크 상자 줄이 칸을 벗어남: {rect}, {line!r}")
            x = x0 + 6 if align == "left" else (x0 + x1 - width) / 2
            for part, advance in zip(parts, widths, strict=True):
                if part in ("□", "☑"):
                    bx, by = round(x + 1), round(cy - box / 2)
                    self.draw.rectangle((bx, by, bx + box, by + box), outline=self.line)
                    if part == "☑":
                        self.draw.line([(bx + box * 0.18, by + box * 0.50),
                                        (bx + box * 0.42, by + box * 0.75),
                                        (bx + box * 0.85, by + box * 0.20)],
                                       fill=color, width=2)
                else:
                    self.draw.text((x, cy), part, font=face, fill=color, anchor="lm")
                x += advance
            cy += line_height

    def row(self, xs, y, height, texts, *, centers=(), **style):
        for index, (left, right, text) in enumerate(zip(xs[:-1], xs[1:], texts, strict=True)):
            self.cell((left, y, right, y + height), str(text),
                      align="center" if index in centers else "left", **style)
        return y + height

    def notice(self, x0, x1, y=45):
        self.cell((x0, y, x1, y + 48), NOTICE, fill="#f9e9e9",
                  size=24, color=RED, align="center", bold=True)

    def rule(self, x0, x1, y, color=None, width=1):
        self.draw.line((x0, y, x1, y), fill=color or self.line, width=width)


def checks(options, selected=None):
    return "    ".join(("☑ " if i == selected else "□ ") + text
                       for i, text in enumerate(options))


def bmi(height_cm, weight_kg):
    return f"{weight_kg / (height_cm / 100)**2:.1f}"


def national():
    # 국가법령정보센터, 별지 제6호 2쪽.
    p = Page(line="#799cc3")
    box = {"outline": True, "align": "center", "size": 20}
    p.cell((1000, 49, 1142, 78), "(4쪽 중 2쪽)", align="center", size=17)
    p.cell((98, 78, 1142, 103), "* 혈액검사 참고치는 검사 방법에 따라 다를 수 있습니다.", size=18)
    p.row([98, 182, 326, 535, 1142], 106, 33, ("구분", "목표질환", "검사항목", "결과 (참고치)"),
          outline=True, centers=(0, 1, 2, 3), size=21)

    height, weight = 173.4, 72.1
    p.cell((98, 139, 182, 399), "계\n측\n검\n사", **box)
    p.cell((182, 139, 326, 266), "비만\n/복부비만", **box)
    p.row([326, 535, 1142], 139, 35,
          ("키(cm) 및 몸무게(kg)", f"{p.value(height, 'ht')}  /  {p.value(weight, 'wt')}"),
          centers=(1,), outline=True, size=20)
    p.row([326, 535, 652, 774, 896, 1018, 1142], 174, 55,
          ("체질량지수(kg/㎡)", bmi(height, weight), "□ 저체중\n(18.5 미만)",
           "☑ 정상\n(18.5-24.9)", "□ 과체중\n(25-29.9)", "□ 비만\n(30 이상)"),
          centers=(1, 2, 3, 4, 5), outline=True, size=19)
    p.row([326, 535, 652, 1142], 229, 37, ("허리둘레(cm)", p.value(82.4, "wc"),
          checks(("정상", "복부비만 (남 90 이상, 여 85 이상)"), 0)),
          centers=(1, 2), outline=True, size=19)
    p.row([182, 326, 535, 1142], 266, 34, ("시각이상", "시력(좌우)", "1.0  /  0.9         □ 교정"),
          centers=(0, 2), outline=True, size=20)
    p.row([182, 326, 535, 1142], 300, 34, ("청각이상", "청력(좌우)",
          "정상 / 정상       □ 교정       ☑ 정상       □ 질환의심(40dB 이상)"),
          centers=(0, 2), outline=True, size=19)
    bp = f"{p.value(127, 'sbp')} / {p.value(76, 'dbp')} mmHg"
    p.row([182, 535, 720, 1142], 334, 65, ("고혈압 (수축기/이완기)", bp,
          "□ 정상    ☑ 고혈압 전단계 (수축기 120-139 또는 이완기 80-89)\n"
          "□ 고혈압의심 (수축기 140 이상 또는 이완기 90 이상)"),
          centers=(0, 1), outline=True, size=16)

    labs = EXAM_LABS
    blood = [
        ("빈혈 등", [("혈색소(g/dL)", p.value(labs["hb"], "hb"), "남 13-16.5\n여 12-15.5", 47)],
         "☑ 정상                   □ 기타\n□ 빈혈 의심"),
        ("당뇨병", [("공복혈당(mg/dL)", p.value(labs["glu"], "glu"), "100 미만", 47)],
         "☑ 정상                   □ 유질환자\n□ 공복혈당장애 의심    □ 당뇨병 의심"),
        ("이상지질혈증", [("총콜레스테롤(mg/dL)", labs["total"], "200 미만", 34),
                      ("고밀도 콜레스테롤(mg/dL)", labs["hdl"], "60 이상", 34),
                      ("중성지방(mg/dL)", labs["tg"], "150 미만", 34),
                      ("저밀도 콜레스테롤(mg/dL)", labs["ldl"], "130 미만", 34)],
         "☑ 정상\n□ 고콜레스테롤혈증 의심\n□ 고중성지방혈증 의심\n□ 낮은 고밀도 콜레스테롤 의심\n□ 유질환자"),
        ("신장질환", [("혈청 크레아티닌(mg/dL)", p.value(labs["crea"], "crea"), "1.5 이하", 35),
                  ("신사구체여과율(e-GFR)\n(mL/min/1.73㎡)", labs["egfr"], "60 이상", 55)],
         "☑ 정상\n□ 신장기능 이상 의심"),
        ("간장질환", [("에이에스티(AST)(IU/L)", p.value(labs["ast"], "ast"), "40 이하", 34),
                  ("에이엘티(ALT)(IU/L)", p.value(labs["alt"], "alt"), "35 이하", 34),
                  ("감마지티피(γGTP)(IU/L)", labs["ggt"], "남 63 이하\n여 35 이하", 47)],
         "☑ 정상\n□ 간기능 이상 의심"),
    ]
    y = 413
    for group, rows, flags in blood:
        start = y
        for label, value, ref, step in rows:
            y = p.row([326, 535, 665, 785], y, step, (label, value, ref),
                      centers=(1, 2), outline=True, size=17)
        p.cell((182, start, 326, y), group, **box)
        p.cell((785, start, 1142, y), flags, outline=True, size=18)
    p.cell((98, 413, 182, y), "혈\n액\n검\n사", **box)

    y += 12
    protein_grade = labs["upro"]
    protein = p.value(checks(("정상", "경계", "단백뇨 의심"), protein_grade),
                      "upro", canonical=protein_grade)
    for section, label, result in [
        ("요검사", "요단백", protein),
        ("영상검사", "흉부촬영", checks(("정상", "비활동성 폐결핵", "질환의심", "기타"), 0)),
        ("진찰", "생활습관", checks(("금연 필요", "절주 필요", "신체활동 필요", "근력운동 필요"))),
    ]:
        y = p.row([98, 182, 326, 1142], y, 40, (section, label, result),
                  centers=(0, 1), outline=True, size=18) + 8

    xs = [98, 238, 331, 470, 1142]
    y = p.row(xs, y + 4, 34, ("구분", "검사대상", "목표질환", "결과"),
              outline=True, centers=(0, 1, 2, 3), size=20)
    for group, condition, result in [
        ("간염검사", "B형간염", "□ 표면항원     □ 표면항체     □ 항체 있음     □ 항체 없음"),
        ("간염검사", "C형간염", "□ 일반     □ 정밀     □ 항체 있음     □ 항체 없음"),
        ("정신건강검사", "우울증", "☑ 우울증상 없음(0-4점)     □ 가벼운 우울증상(5-9점)"),
        ("정신건강검사", "조기정신증", "□ 증상없음     □ 전문의 진단 필요"),
        ("골밀도검사", "골다공증", "□ 고관절     □ 요추      □ 정상     □ 골감소증     □ 골다공증"),
        ("폐기능검사", "만성폐쇄성\n폐질환", "□ 1초노력호기량    □ 노력성폐활량    □ FEV₁/FVC"),
        ("인지기능장애검사", "인지기능장애", "□ 특이소견 없음     □ 인지기능 저하 의심"),
        ("노인신체기능검사", "신체기능저하", "□ 정상     □ 신체기능저하"),
        ("노인기능평가", "낙상·일상생활", "□ 정상     □ 낙상 고위험자     □ 일상생활 도움 필요"),
    ]:
        eligible = "☑" if condition == "우울증" else "□"
        y = p.row(xs, y, 61, (group, eligible, condition, result),
                  centers=(0, 1, 2), outline=True, size=17)
    p.cell((98, y + 8, 1142, y + 43), "검사대상에 표시가 없는 항목은 시행하지 않았습니다.", size=18)
    p.notice(98, 1142, y + 52)
    return p


def hospital():
    # Kouhoku Hospital 빈 양식. 좌측 계측·요검사·촬영, 우측 혈액·심전도.
    p = Page(line="#70767c")
    p.notice(56, 1184)
    p.cell((56, 112, 1184, 182), "종합건강검진 결과표", size=38, align="center", bold=True)
    p.rule(455, 785, 171)
    p.row([56, 183, 500, 600, 772, 1184], 203, 49,
          ("성명", NAME, "성별", "여", CENTER), outline=True)
    p.row([56, 183, 500, 681, 850, 1184], 252, 47,
          ("생년월일", "****", "등록번호", "****", "검진 구분  종합"), outline=True)
    p.row([56, 212, 1184], 299, 48, ("과거력", "특이사항 없음"), outline=True)
    p.row([56, 212, 1184], 347, 65, ("자각 증상", "없음"), outline=True)

    ht, wt = 162.8, 56.4
    total, hdl, tg = 177, 69, 80
    protein = p.value("미량(±)", "upro", canonical=1)
    left = [
        ("신체\n계측", [("신장", p.value(ht, "ht") + " cm"), ("체중", p.value(wt, "wt") + " kg"),
                 ("복부둘레", p.value(74.2, "wc") + " cm"), ("BMI", bmi(ht, wt) + " kg/㎡"),
                 ("시력 (우)", "1.2"), ("시력 (좌)", "1.0"),
                 ("청력 우 1000 Hz", "정상"), ("청력 우 4000 Hz", "정상"),
                 ("청력 좌 1000 Hz", "정상"), ("청력 좌 4000 Hz", "정상")]),
        ("혈압", [("수축기/이완기", f"{p.value(113, 'sbp')} / {p.value(68, 'dbp')} mmHg")]),
        ("소변\n검사", [("요당", "음성"), ("요단백", protein), ("유로빌리노겐", "정상"),
                   ("요잠혈", "음성")]),
    ]
    hgb, rbc, hct = 12.9, 4.36, 39.1
    right = [
        ("일반\n혈액", [("적혈구", f"{rbc} ×10^6/μL"), ("혈색소", p.value(hgb, "hb") + " g/dL"),
                   ("헤마토크릿", f"{hct} %"), ("백혈구", "5.8 ×10³/μL")]),
        ("간기능", [("AST(GOT)", p.value(20, "ast") + " IU/L"),
                 ("ALT(GPT)", p.value(17, "alt") + " IU/L"), ("γ-GTP", "18 IU/L")]),
        ("지질", [("HDL-C", f"{hdl} mg/dL"), ("LDL-C (계산)", f"{total - hdl - tg / 5:.0f} mg/dL"),
                ("중성지방", f"{tg} mg/dL")]),
        ("혈당", [("공복혈당", p.value(88, "glu") + " mg/dL")]),
        ("기타", [("총콜레스테롤", f"{total} mg/dL"),
                ("혈청 크레아티닌", p.value(0.73, "crea") + " mg/dL"),
                ("혈청 요산", p.value(4.3, "uric") + " mg/dL"),
                ("당화혈색소", p.value(5.3, "hba1c") + " %"),
                ("혈소판", "248 ×10³/μL"), ("혈청 칼슘", "9.3 mg/dL")]),
    ]

    def panel(xs, groups):
        y = 412
        for group, results in groups:
            start = y
            for label, value in results:
                y = p.row(xs[1:], y, 48, (label, value), outline=True, size=21)
            p.cell((xs[0], start, xs[1], y), group, outline=True,
                   fill="#f5f5f3", align="center", size=21)
        return y

    ly = panel([56, 168, 377, 620], left)
    ry = panel([620, 738, 950, 1184], right)
    p.cell((56, ly, 168, 1370), "흉부\nX선", outline=True, align="center")
    p.cell((168, ly, 620, 1370), "정면 촬영\n특이 소견 없음", outline=True, size=21)
    p.cell((620, ry, 738, 1370), "심전도", outline=True, align="center")
    p.cell((738, ry, 1184, 1370), "정상 동율동", outline=True, size=21)
    p.row([56, 212, 1184], 1370, 120, ("종합 소견", "요단백 미량. 기타 특이 소견 없음."),
          outline=True)
    p.row([56, 212, 620, 1184], 1490, 60, ("검진일", DATE, CENTER), outline=True)
    return p


def laboratory():
    # Quest 공개 견본 2쪽. 상단 정보 세 구획, 가는 격자, 참고치와 단위를 같은 열에 둔다.
    # SD의학연구소 공개 안내 19쪽처럼 판정(L/H) 칸은 수치 앞에 둔다.
    p = Page(line="#a6abad")
    p.notice(64, 1176)
    p.cell((64, 108, 1176, 174), "검체검사 결과보고서  /  Laboratory Report",
           size=34, bold=True)
    specs = [
        ("수검자 / Patient", f"{NAME}    여 / F\n생년월일  ****\n등록번호  ****"),
        ("검체 / Specimen", f"채취일  {DATE}  08:41\n접수일  {DATE}  09:08\n검체  Serum · EDTA · Urine"),
        ("검사기관 / Laboratory", f"{CENTER}\n보고일  2026-11-19\n공복  10시간"),
    ]
    xs = [64, 425, 800, 1176]
    for left, right, (label, details) in zip(xs[:-1], xs[1:], specs, strict=True):
        p.cell((left, 190, right, 223), label, fill="#e4ebe9", outline=True, size=20)
        p.cell((left, 223, right, 322), details, outline=True, size=20)
    hb, rbc, hct = 128, 4.45, 39.0  # Hb는 g/L, RBC는 10^6/μL, Hct는 %.
    sections = [
        ("일반혈액 / Hematology  ·  EDTA whole blood", [
            ("백혈구 / WBC", 6.4, "10³/μL", 4.0, 10.0, None),
            ("적혈구 / RBC", rbc, "10^6/μL", 3.8, 5.1, None),
            ("혈색소 / Hemoglobin", hb, "g/L", 120, 155, SKIP),
            ("적혈구용적률 / Hematocrit", hct, "%", 35, 46, None),
            ("평균적혈구용적 / MCV", f"{10 * hct / rbc:.1f}", "fL", 80, 100, None),
            ("평균적혈구혈색소 / MCH", f"{hb / rbc:.1f}", "pg", 27, 34, None),
            ("평균적혈구혈색소농도 / MCHC", f"{100 * hb / hct:.0f}", "g/L", 320, 360, None),
            ("혈소판 / Platelets", 231, "10³/μL", 150, 400, None),
            ("당화혈색소 / Hemoglobin A1c", 5.9, "% of total Hgb", 4.0, 5.6, "hba1c"),
        ]),
        ("임상화학 / Clinical chemistry  ·  Serum", [
            ("공복혈당 / Fasting glucose", 105, "mg/dL", 70, 99, "glu"),
            ("혈청 크레아티닌 / Creatinine", 0.76, "mg/dL", 0.51, 0.95, "crea"),
            ("요소질소 / BUN", 14, "mg/dL", 7, 20, None),
            ("혈청 요산 / Uric acid", 6.5, "mg/dL", 2.5, 6.0, "uric"),
            ("AST (GOT)", 24, "U/L", 0, 32, "ast"),
            ("ALT (GPT)", 38, "U/L", 0, 33, "alt"),
            ("알칼리인산분해효소 / ALP", 78, "U/L", 35, 104, None),
            ("나트륨 / Sodium", 141, "mmol/L", 136, 145, None),
            ("칼륨 / Potassium", 4.3, "mmol/L", 3.5, 5.1, None),
            ("총빌리루빈 / Total bilirubin", 0.6, "mg/dL", 0.2, 1.2, None),
        ]),
    ]
    xs = [64, 525, 600, 738, 1176]
    y = p.row(xs, 345, 40, ("검사명 / Test", "L/H", "결과 / Result", "참고범위 및 비고 / Reference"),
              centers=(1,), outline=True, fill="#dce1e1", size=22)
    for group, rows in sections:
        p.cell((64, y, 1176, y + 39), group, outline=True, fill="#f1f4f4", bold=True, size=21)
        y += 39
        for label, value, unit, low, high, code in rows:
            flag = "H" if float(value) > high else "L" if float(value) < low else ""
            y = p.row(xs, y, 37, (label, flag, p.value(value, code), f"{low}–{high} {unit}"),
                      centers=(1,), outline=True, size=20, color="#234c79" if flag else INK)

    p.cell((64, y, 1176, y + 39), "요화학 / Urine chemistry  ·  Spot urine",
           outline=True, fill="#f1f4f4", bold=True, size=21)
    y += 39
    urine_crea, albumin_limit = 45, 1.35
    for label, result, ref in [
        ("소변 크레아티닌 / Urine creatinine", urine_crea, "mg/dL  ·  무작위뇨"),
        ("소변 알부민 / Urine albumin", f"<{albumin_limit}", "mg/L  ·  정량한계"),
        ("알부민/크레아티닌비 / ACR", p.value(f"<{albumin_limit * 100 / urine_crea:g}", "acr"),
         "<30 mg/g  ·  알부민 정량한계 적용"),
        ("요단백 / Protein, urine", p.value("Trace?", "upro", canonical=1, optional=True), "음성 / Negative"),
        ("요비중 / Specific gravity", "1.012", "1.005–1.030"),
    ]:
        y = p.row(xs, y, 37, (label, "", result, ref), outline=True, size=20)
    p.cell((64, y + 12, 1176, y + 48), "H  참고범위 초과     L  참고범위 미만     ?  재확인 전 잠정 판독", size=19)
    return p


def history():
    # MyGuide to Health 17쪽. 참고범위는 검사명 아래, 최근 결과만 색을 준다.
    p = Page(line="#bdc0bc")
    p.notice(72, 1168)
    p.cell((72, 117, 1168, 183), "검진 결과 비교  /  Medical Summary", bold=True, size=37)
    p.rule(72, 1168, 187)
    p.cell((72, 202, 480, 322),
           f"{NAME}   여\n등록번호  ****   생년월일  ****\n{CENTER}", size=24)
    p.cell((500, 202, 1168, 322),
           f"검진일  {DATE}\n최근 검사와 이전 검사를 왼쪽부터 표시합니다.\n—  해당 회차 결과 없음", size=23, color=GRAY)
    x = [72, 418, 554, 690, 826]
    p.row(x, 347, 40, ("", date.fromisoformat(DATE).strftime("%m/%d/%y"), "11/2024", "10/2022"),
          centers=(1, 2, 3), size=23, color=GRAY)
    groups = [
        ("당대사", [
            ("공복혈당", "70–99 mg/dL", "glu", (101, 96, 89), True),
            ("당화혈색소", "4.0–5.6 %", "hba1c", (5.6, 5.4, 5.3), False),
        ]),
        ("지질", [
            ("총콜레스테롤", "200 mg/dL 미만", None, (194, 205, 199), False),
            ("고밀도 콜레스테롤", "50 mg/dL 이상", None, (68, 66, 61), False),
            ("중성지방", "150 mg/dL 미만", None, (100, 110, 95), False),
        ]),
        ("신체 계측", [
            ("신장 (cm)", "", "ht", (165.2, 165.3, 165.2), None),
            ("체중 (kg)", "", "wt", (61.3, 63.8, 65.2), None),
            ("허리둘레", "85 cm 미만", "wc", (79.4, 82.0, "—"), False),
            ("혈압 (수축기/이완기)", "120/80 mmHg 미만", ("sbp", "dbp"),
             ((116, 74), (119, 78), (122, 80)), False),
        ]),
        ("간·신장", [
            ("AST", "0–32 U/L", "ast", (22, 28, 26), False),
            ("ALT", "0–33 U/L", "alt", (20, 34, 31), False),
            ("혈청 크레아티닌", "0.51–0.95 mg/dL", "crea", (0.78, 0.83, 0.79), False),
        ]),
    ]
    y = 396
    for group, rows in groups:
        p.cell((x[0], y, x[-1], y + 48), group, size=27, bold=True)
        p.rule(x[0], x[-1], y + 48, color="#2e3834", width=3)
        y += 58
        for label, ref, code, values, high in rows:
            current, *past = values
            if isinstance(code, tuple):
                current = "/".join(p.value(v, k) for v, k in zip(current, code, strict=True))
                past = ["/".join(map(str, pair)) for pair in past]
            else:
                current = p.value(current, code)
            color = RED if high else "#276143" if high is False else INK
            label = ("!  " if high else "✓  " if high is False else "") + label
            p.cell((x[0], y, x[1], y + 33), label, size=24, color=color)
            if ref:
                p.cell((x[0] + 24, y + 34, x[-1], y + 62), f"(참고  {ref})", size=18, color=GRAY)
            p.cell((x[1], y, x[2], y + 44), current, size=24, color=color, align="center")
            p.row(x[2:], y, 44, past, centers=(0, 1), size=24, color=GRAY)
            p.rule(x[0], x[-1], y + 66)
            y += 72
    p.rule(72, 1168, 1604)
    p.cell((72, 1616, 1168, 1667), "✓  최근 결과 참고범위 내       !  최근 결과 참고범위 밖", size=21, color=GRAY)
    return p


def panels():
    # Labcorp 공개 안내 견본의 점·색 띠·상세 항목을 가로 요약지에 배치한다.
    p = Page((H, W), line="#c2ccd0")
    p.notice(70, 1684)
    p.cell((70, 118, 1684, 188), "검사 결과 요약  /  Results at a glance",
           size=43, bold=True, color="#203b50")
    p.cell((70, 196, 1684, 248),
           f"{CENTER}    {NAME}    남    생년월일 ****    등록번호 ****    검사일 {DATE}",
           size=25, fill="#eaf0f3")
    total, hdl, tg = 219, 62, 145
    cards = [
        ("공복혈당", 109, "glu", "mg/dL", (60, 100, 126, 150), ("<100", "100–125", "≥126"),
         ("정상", "경계", "높음"), ("#74b687", "#e2b54f", "#d67877"), "공복 검체에서 측정"),
        ("당화혈색소", 5.8, "hba1c", "%", (4, 5.7, 6.5, 7.5), ("<5.7", "5.7–6.4", "≥6.5"),
         ("정상", "경계", "높음"), ("#74b687", "#e2b54f", "#d67877"), "전혈 검체에서 측정"),
        ("혈청 요산", 6.6, "uric", "mg/dL", (2.2, 3.4, 7.0, 9), ("<3.4", "3.4–7.0", ">7.0"),
         ("낮음", "정상", "높음"), ("#e2b54f", "#74b687", "#d67877"), "성인 남성 참고범위"),
        ("총콜레스테롤", total, None, "mg/dL", (120, 200, 240, 280), ("<200", "200–239", "≥240"),
         ("정상", "경계", "높음"), ("#74b687", "#e2b54f", "#d67877"), "혈청 지질 검사"),
        ("LDL 콜레스테롤", total - hdl - tg // 5, None, "mg/dL", (55, 100, 130, 185),
         ("<100", "100–129", "≥130"), ("적정", "적정 근접", "경계 이상"),
         ("#74b687", "#84b6c6", "#e2b54f"), "총콜레스테롤 - HDL - 중성지방/5로 계산"),
        ("중성지방", tg, None, "mg/dL", (70, 150, 200, 250), ("<150", "150–199", "≥200"),
         ("정상", "경계", "높음"), ("#74b687", "#e2b54f", "#d67877"), f"같은 검체의 HDL  {hdl} mg/dL"),
    ]
    for i, (label, value, code, unit, edges, refs, names, colors, note) in enumerate(cards):
        x = 70 + i % 3 * 550
        y = 302 + i // 3 * 401
        p.cell((x, y, x + 514, y + 365), outline=True)
        p.cell((x + 1, y + 1, x + 513, y + 63), label, fill="#eff3f5", size=29, bold=True)
        p.cell((x + 19, y + 78, x + 494, y + 123), note, size=20, color=GRAY)
        bar_x, bar_end = x + 26, x + 488

        def position(v):
            return round(bar_x + (v - edges[0]) / (edges[-1] - edges[0]) * (bar_end - bar_x))

        bar_y = y + 217
        for low, high, ref, name, color in zip(edges[:-1], edges[1:], refs, names, colors, strict=True):
            left, right = position(low), position(high)
            p.draw.rectangle((left, bar_y, right, bar_y + 19), fill=color)
            p.cell((left, bar_y + 29, right, bar_y + 89), f"{name}\n{ref}", align="center", size=19)
        point = position(value)
        # 현재값은 표의 결과 열 대신 눈금의 말풍선 하나로 제시한다.
        left = min(max(point - 87, x + 12), x + 328)
        p.cell((left, bar_y - 62, left + 174, bar_y - 12),
               f"{p.value(value, code)} {unit}", align="center", size=25, bold=True,
               fill="#e5edf0", color="#203b50")
        p.draw.polygon([(point - 8, bar_y - 12), (point + 8, bar_y - 12),
                        (point, bar_y + 4)], fill="#203b50")
    p.rule(70, 1684, 1130)
    p.cell((70, 1139, 1684, 1185), "삼각형은 해당 검사의 측정값 또는 계산값 위치를 나타냅니다.",
           size=22, color=GRAY)
    return p


def blood():
    # 국가법령정보센터, 별지 제19호. 제목 옆 번호 칸, 의뢰·채취·시행·통보일 묶음,
    # 검체종류 띠와 분류코드 → 검사명 → 검사방법 → 단위 → 검사결과 → 판정 → 참고치 순서.
    p = Page(line="#888e93")
    gray = "#e2e4e5"
    box = {"outline": True, "align": "center", "size": 20}
    label_box = box | {"fill": gray}
    p.notice(110, 1130)
    p.cell((110, 117, 230, 180), "검진기관\n관리번호", **label_box)
    p.cell((230, 117, 347, 180), "****", **box)
    p.cell((347, 117, 893, 180), "건강검진 검체검사 결과지", size=37, align="center", bold=True)
    p.cell((893, 117, 1016, 180), "수탁기관\n접수번호", **label_box)
    p.cell((1016, 117, 1130, 180), "****", **box)
    quarters = [110, 347, 620, 893, 1130]
    p.row(quarters, 180, 33, ("위탁기관명", "위탁기관기호", "담당의사", "전화번호"),
          centers=(0, 1, 2, 3), outline=True, fill=gray, size=20)
    p.row(quarters, 213, 40, (CENTER, "****", "—", "****"),
          centers=(0, 1, 2, 3), outline=True, size=20)
    thirds = [110, 450, 790, 1130]
    p.row(thirds, 267, 46, ("건강검진 수검자 성명", "주민등록번호", "건강보험증번호\n(의료급여증번호)"),
          centers=(0, 1, 2), outline=True, fill=gray, size=19)
    p.row(thirds, 313, 41, (f"{NAME} · 남", "****", "****"),
          centers=(0, 1, 2), outline=True, size=21)
    p.cell((110, 354, 234, 426), "검체 채취일\n및 시간", **label_box)
    p.cell((234, 354, 450, 426), f"{DATE}\n08:37", **box)
    for y, label in ((354, "검사 의뢰일"), (390, "검사 시행일")):
        p.cell((450, y, 607, y + 36), label, **label_box)
        p.cell((607, y, 790, y + 36), DATE, **box)
    p.cell((790, 354, 941, 426), "결과통보일", **label_box)
    p.cell((941, 354, 1130, 426), "2026-11-19", **box)

    labs = EXAM_LABS
    rbc, hct = 5.05, 45.2
    # 항목별 참고치는 가상 검사실의 예시 범위다. 별지에 없는 분류코드는 비운다.
    sections = [
        ("EDTA 전혈", [
            ("누-000(D0002)", "혈색소", "광도법", "g/dL", "hb", labs["hb"], 13.0, 16.5),
            ("—", "백혈구수 (WBC)", "유세포분석법", "10³/μL", SKIP, 5.9, 4.0, 10.0),
            ("—", "적혈구수 (RBC)", "전기저항법", "10^6/μL", SKIP, rbc, 4.2, 6.0),
            ("—", "적혈구용적률 (Hct)", "계산", "%", SKIP, hct, 39, 51),
            ("—", "평균적혈구용적 (MCV)", "계산", "fL", SKIP, round(10 * hct / rbc, 1), 80, 100),
            ("—", "평균적혈구혈색소 (MCH)", "계산", "pg", SKIP, round(10 * labs["hb"] / rbc, 1), 27, 34),
            ("—", "평균적혈구혈색소농도 (MCHC)", "계산", "g/dL", SKIP, round(100 * labs["hb"] / hct, 1), 32, 36),
            ("—", "혈소판수 (PLT)", "전기저항법", "10³/μL", SKIP, 241, 150, 400),
            ("—", "당화혈색소 (HbA1c)", "액체크로마토그래피", "%", "hba1c", 5.4, 4.0, 5.6),
        ]),
        ("혈청", [
            ("누-302(D3022)", "공복혈당", "헥소키나아제법", "mg/dL", "glu", labs["glu"], 70, 99),
            ("누-261(D2611)", "총콜레스테롤", "효소비색법", "mg/dL", SKIP, labs["total"], None, 199),
            ("누-261(D2613)", "고밀도콜레스테롤", "직접법", "mg/dL", SKIP, labs["hdl"], 60, None),
            ("누-260(D2263)", "중성지방", "효소비색법", "mg/dL", SKIP, labs["tg"], None, 149),
            ("—", "저밀도콜레스테롤 (계산치)", "프리드왈드식", "mg/dL", SKIP, labs["ldl"], None, 129),
            ("누-186(D1860)", "에이에스티 (AST)", "효소활성법", "U/L", "ast", labs["ast"], None, 40),
            ("누-185(D1850)", "에이엘티 (ALT)", "효소활성법", "U/L", "alt", labs["alt"], None, 35),
            ("누-189(D1890)", "감마지티피 (γ-GTP)", "효소활성법", "U/L", SKIP, labs["ggt"], None, 63),
            ("누-228(D2280)", "혈청 크레아티닌", "효소법", "mg/dL", "crea", labs["crea"], 0.70, 1.20),
            ("—", "신사구체여과율 (계산치)", "CKD-EPI", "mL/min/\n1.73 m²", SKIP, labs["egfr"], 60, None),
            ("—", "요소질소 (BUN)", "요소분해효소법", "mg/dL", SKIP, 16, 7, 20),
            ("—", "혈청 요산", "요산분해효소법", "mg/dL", "uric", 7.3, 3.4, 7.0),
        ]),
        ("소변", [
            ("—", "요단백", "시험지봉법", "", "upro", labs["upro"], None, None),
            ("—", "요당", "시험지봉법", "", SKIP, "음성", None, None),
            ("—", "요잠혈", "시험지봉법", "", SKIP, "음성", None, None),
            ("—", "요비중", "시험지봉법", "", SKIP, 1.020, 1.005, 1.030),
            ("—", "요산도 (pH)", "시험지봉법", "", SKIP, 6.0, 5.0, 8.0),
        ]),
    ]
    cols = [110, 275, 535, 705, 800, 917, 981, 1130]
    y = 441
    p.cell((110, y, 1130, y + 34), f"검체종류  {sections[0][0]}", outline=True, fill=gray, bold=True)
    y = p.row(cols, y + 34, 34, ("분류코드", "검사명", "검사방법", "단위", "검사결과", "판정", "참고치"),
              centers=(0, 1, 2, 3, 4, 5, 6), outline=True, fill=gray, size=20)
    for index, (specimen, rows) in enumerate(sections):
        if index:
            p.cell((110, y, 1130, y + 34), f"검체종류  {specimen}", outline=True, fill=gray, bold=True)
            y += 34
        for classification, name, method, unit, code, value, low, high in rows:
            flag = "정상"
            if code == "upro":
                result = p.value(("음성", "미량(±)", "양성(+)")[value], code, canonical=value)
                flag = ("정상", "경계", "높음")[value]
            else:
                result = p.value(value, code)
            if low is None and high is None:
                ref = "음성"
            elif low is None:
                ref = f"≤{high}"
            elif high is None:
                ref = f"≥{low}"
            else:
                ref = f"{low}–{high}"
            if name == "요비중":
                result, ref = f"{value:.3f}", f"{low:.3f}–{high:.3f}"
            if low is not None and value < low:
                flag = "낮음"
            if high is not None and value > high:
                flag = "높음"
            step = 48 if "\n" in unit else 33
            y = p.row(cols, y, step, (classification, name, method, unit, result, flag, ref),
                      centers=(0, 3, 4, 5, 6), outline=True, size=18,
                      color=RED if flag != "정상" else INK)

    y = p.row([110, 260, 1130], y + 12, 37, ("기타사항", "공복 검체. 저밀도콜레스테롤은 계산치."),
              outline=True, size=19)
    y = p.row(thirds, y, 34, ("수탁기관명칭", "수탁기관기호", "전화번호"),
              centers=(0, 1, 2), outline=True, fill=gray, size=19)
    p.row(thirds, y, 38, (CENTER, "****", "****"), centers=(0, 1, 2), outline=True, size=19)
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    expected = {}
    for seed, make in enumerate((national, hospital, laboratory, history, panels, blood), start=140):
        page = make()
        clean = page.image
        if clean.size == (H, W):
            # 기존 photograph는 세로 종이 크기를 사용한다. 돌려서 촬영한 뒤 방향을 되돌린다.
            photo = photograph(clean.transpose(Image.Transpose.ROTATE_90), seed)
            photo = photo.transpose(Image.Transpose.ROTATE_270)
        else:
            photo = photograph(clean, seed)
        for kind, img in (("clean", clean), ("photo", photo)):
            filename = f"{make.__name__}_{kind}.jpg"
            img.save(OUT / filename, quality=88)
            expected[filename] = page.expected
    (OUT / "expected.json").write_text(json.dumps(expected, ensure_ascii=False, indent=1),
                                       encoding="utf-8")


if __name__ == "__main__":
    main()

"""카톡·슬랙 링크 미리보기에 뜨는 그림을 그린다 → public/og.png

    python3 make_preview_image.py

**왜 스크립트로 두나** — 문구가 바뀌면 그림도 바뀌어야 한다. 손으로 그리면
문구만 고치고 그림은 옛것이 남는다. 모델 파일을 코드로 만드는 것과 같은 이유다.

크기는 1200×630 이다. 카카오는 800×400 이상을 권하고, 1200×630 은 슬랙·
트위터·링크드인이 공통으로 쓰는 크기다. **PNG 로 둔다** — SVG 는 미리보기에서
안 그려지는 곳이 많다.

색과 글꼴은 `public/index.html` 과 같게 둔다. 강조색 #2C5E5A, 글꼴은
Apple SD Gothic Neo — 화면이 쓰는 기기 기본 글꼴이다.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

여기 = Path(__file__).resolve().parent
글꼴길 = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
굵기 = {"regular": 0, "medium": 2, "semibold": 4, "bold": 6, "light": 8}

W, H = 1200, 630
먹 = (0, 0, 0)
강조 = (0x2C, 0x5E, 0x5A)


def load_font(크기, 굵게="regular"):
    return ImageFont.truetype(글꼴길, 크기, index=굵기[굵게])


def text_width(d, s, f):
    a, _, b, _ = d.textbbox((0, 0), s, font=f)
    return b - a


def draw_preview(out: Path) -> Path:
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)

    # **가운데로 모은다.** 카톡·슬랙은 자리에 따라 그림을 가운데 기준으로
    # 자른다. 왼쪽에 몰아 두면 잘릴 때 글이 통째로 날아간다.
    draw_centered = lambda s, f, y, c: d.text(((W - text_width(d, s, f)) // 2, y), s, font=f, fill=c)

    # 위아래 강조 띠. 색 하나만 쓴다 — 여러 색을 쓰면 의료 광고처럼 보인다.
    d.rectangle([0, 0, W, 10], fill=강조)

    draw_centered("검사를 받아볼 만한지", load_font(78, "bold"), 108, 강조)

    f설명 = load_font(38, "regular")
    for i, 줄 in enumerate(["피 뽑지 않고, 평소 아는 것만으로",
                           "혈액검사 결과를 가늠해 봐요"]):
        draw_centered(줄, f설명, 228 + i * 56, (72, 72, 72))

    # 카드 셋. 화면의 카드 이름과 **같아야 한다** — 다르면 열었을 때 딴 것이 뜬다.
    f = load_font(34, "medium")
    이름들 = ("혈당", "혈중 지질", "요산")
    폭 = [text_width(d, n, f) + 58 for n in 이름들]
    cy, h, 틈 = 388, 72, 18
    cx = (W - (sum(폭) + 틈 * (len(폭) - 1))) // 2
    for 이름, w in zip(이름들, 폭):
        d.rounded_rectangle([cx, cy, cx + w, cy + h], radius=36,
                            outline=강조, width=3)
        d.text((cx + 29, cy + 18), 이름, font=f, fill=강조)
        cx += w + 틈

    draw_centered("진단이 아니에요 · 국민건강영양조사 자료로 만들었어요",
         load_font(28, "regular"), 516, (145, 145, 145))

    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, "PNG", optimize=True)
    return out


if __name__ == "__main__":
    p = draw_preview(여기 / "public" / "og.png")
    print(f"{p} · {p.stat().st_size / 1024:.0f} KB · {Image.open(p).size}")
    if "--open" in sys.argv:
        import subprocess
        subprocess.run(["open", str(p)], check=False)

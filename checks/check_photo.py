"""합성 입력과 가짜 Gemini 응답으로 사진에서 결과까지 검산한다."""
import base64
import io
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.index import app, photo_extract

ok = 0


def check(cond, detail=""):
    """assert 는 python -O 에서 사라지므로 직접 멈춘다. 어느 줄인지는 traceback 이 보여준다."""
    global ok
    if not cond:
        raise RuntimeError(f"사진 API 검산 실패 {detail}")
    ok += 1


sample = dict(age=35, male=1, fasted=True, diabetes=False, pregnant=False, menstruating=False,
              glu=102, ast=28, alt=35, hb=15.2, crea=0.98, upro=0, sbp=125, dbp=82, ht=175,
              wt=78, wc=86, hba1c=None, uric=None, acr=None)

with TestClient(app) as client, patch.dict(os.environ, GEMINI_API_KEY=""):
    def predict(**overrides):
        return client.post("/api/photo/predict", json=sample | overrides)

    page_html = client.get("/photo.html")
    check(page_html.status_code == 200)
    # 추정 결과에는 기준과 진단이 아니라는 안내가 함께 나와야 한다.
    for text in ["6.1% 이상", "7.0mg/dL 이상", "30mg/g 이상", "이 결과는 진단이 아니에요."]:
        check(text in page_html.text, text)
    check(not client.get("/api/photo/fields").json()["enabled"])
    result = predict().json()
    print(result)
    check(set(result) == {"hba1c", "uric", "acr"})
    check(all(0 < v["probability"] < 1 for v in result.values()))
    for bad in [dict(age=18), dict(pregnant=True), dict(upro=3), dict(glu=None), dict(fasted=1),
                dict(crea=0), dict(male=True), dict(dbp=130), dict(uric=-1), dict(extra=1)]:
        check(predict(**bad).status_code == 422)
    for condition in [dict(glu=110), dict(fasted=False), dict(diabetes=True)]:
        check("reason" in predict(**condition).json()["hba1c"])
    check("reason" in predict(menstruating=True).json()["acr"])
    check(predict(uric=6.2).json()["uric"] == {"measured": 6.2})
    # 70세 이상 여성은 요산 확률만 숨긴다. 실측값과 나머지 두 항목은 그대로다.
    for age, male, hidden in [(69, 0, False), (70, 0, True), (83, 0, True), (70, 1, False)]:
        r = predict(age=age, male=male).json()
        check(set(r["uric"]) == ({"reason"} if hidden else {"probability"}))
        check("probability" in r["hba1c"] and "probability" in r["acr"])
    check(predict(age=70, male=0, uric=6.2).json()["uric"] == {"measured": 6.2})
    # 학습 자료의 80은 "80세 이상 전부"다 — D-050.
    check(predict(age=79).json() != predict(age=80).json())
    check(predict(age=80).json() == predict(age=83).json() == predict(age=120).json())
    path = "/api/photo/extract"
    check(client.post(path).status_code == 503)
    os.environ["GEMINI_API_KEY"] = "mock"
    check(client.post(path).status_code == 400)
    jpg = b"\xff\xd8\xfftest\xff\xd9"

    def post(content, sizes, **more):
        return client.post(path, content=content, headers={
            "content-type": "application/octet-stream", "x-photo-consent": "yes", "x-photo-sizes": sizes} | more)

    check(post(b"bad", "3").status_code == 400)
    check(post(b"x" * 4000001, "4000001").status_code == 413)
    check(post(jpg, "9", **{"x-photo-consent": "no"}).status_code == 400)
    # 크기 목록이 본문과 맞지 않거나 5장이면 받지 않는다. 가운데 한 장이 JPEG 가 아니어도 그렇다.
    for content, sizes in [(jpg, "8"), (jpg, "10"), (jpg, ""), (jpg, "-9"), (jpg, "9,0"), (jpg * 2, "18,9"),
                           (jpg * 2, "8,10"), (jpg * 5, "9,9,9,9,9"), (jpg + b"x" * 9 + jpg, "9,9,9")]:
        check(post(content, sizes).status_code == 400, (len(content), sizes))

    def send(pages, photos=None):
        """가짜 Gemini 답을 넣고 앱의 응답과 Gemini 로 나간 요청을 받는다."""
        n = photos or len(pages)
        reply = {"candidates": [{"content": {"parts": [{"text": json.dumps({"pages": pages})}]}}]}
        with patch.object(photo_extract, "urlopen", return_value=io.BytesIO(json.dumps(reply).encode())) as gemini:
            r = post(b"".join(b"\xff\xd8\xff%d\xff\xd9" % i for i in range(n)), ",".join(["6"] * n))
        return r, gemini

    def page(rows, columns=("결과",), date="", date_label="검진일"):
        base = dict(label="검사", column=columns[0] if columns else "", unit="", flag="", flag_header="")
        return dict(date_label=date_label, date=date, columns=list(columns), rows=[base | r for r in rows])

    def read(rows, columns=("결과",)):
        return send([page(rows, columns)])[0].json()["values"]

    check(read([dict(code=k, raw=v, unit=u) for k, v, u in [
        ("glu", "99", "mg/dL"), ("upro", "±", ""), ("hb", "132", "g/L"),
        ("acr", "<3", "mg/g"), ("ast", "20", "U/L"), ("ast", "21", "U/L")]]) == {"glu": 99, "upro": 1})
    # 같은 뜻의 다른 표기만 받는다. 뜻을 단정할 수 없으면 비운다(None).
    for code, raw, unit, expected in [
            ("glu", "98", "㎎/dL", 98), ("glu", "98", "㎎/㎗", 98), ("sbp", "120", "㎜Hg", 120),
            ("ht", "175", "㎝", 175), ("wt", "78", "㎏", 78),
            ("ast", "28", "IU/L", 28), ("alt", "35", "IU/ℓ", 35), ("glu", "98", "IU/L", None),
            ("glu", "5.4", "mmol/L", None), ("glu", "10²", "mg/dL", None), ("glu", "9999", "mg/dL", None),
            *[("alt", v, "U/L", 52) for v in ("52", "52 H", "52H", "52 High", "52 높음", "52▲", "52 L")],
            *[("alt", v, "U/L", None) for v in ("<52", "＜52", "≤52", "52 미만", "+52", "52+", "52*",
                                                "5_2", "52 53", "5 2", "약 52", "")],
            ("upro", "음성(-)", "", 0), ("upro", "음성 (−)", "", 0), ("upro", "약양성(±)", "", 1),
            ("upro", "±", "", 1), ("upro", "+", "", 2), ("upro", "+1", "", 2), ("upro", "＋１", "", 2),
            ("upro", "양성(+1)", "", 2), ("upro", "음성(+)", "", None), ("upro", "+-", "", None),
            ("upro", "정상", "", 0), ("upro", "경계", "", 1), ("upro", "단백뇨 의심", "", 2), ("upro", "의심", "", None),
            ("upro", "+?", "", None)]:
        got = read([dict(code=code, raw=raw, unit=unit)])
        check(got == ({} if expected is None else {code: expected}), (code, raw, unit, got))
    # 판정 칸은 무시하되, 부등호가 그리로 떨어져 나왔으면 비운다.
    glu = dict(code="glu", raw="108", unit="mg/dL")
    check(read([glu | dict(flag="+", flag_header="판정")]) == {"glu": 108})
    check(read([glu | dict(flag="<")]) == {})
    # 검사명이 항목과 맞지 않으면 비운다.
    for code, raw, unit, label, filled in [
            ("crea", "44", "mg/dL", "크레아티닌 (소변)", False), ("crea", "44", "mg/dL", "Creatinine, urine", False),
            ("crea", "0.9", "mg/dL", "혈청 크레아티닌", True), ("uric", "7.4", "mg/dL", "요산(Uric acid)", True),
            ("hb", "5.8", "g/dL", "당화혈색소", False), ("hba1c", "5.8", "%", "HbA1c", True),
            ("hba1c", "14.1", "%", "혈색소", False), ("acr", "7.7", "mg/g", "소변 알부민/크레아티닌비", True)]:
        check(bool(read([dict(code=code, raw=raw, unit=unit, label=label)])) == filled, (code, label))
    # 한 칸에 두 값이면 검사명에 적힌 순서로 나눈다. 순서를 모르거나 단위가 맞지 않으면 비운다.
    for label, raw, unit, codes, want in [
            ("키(cm) 및 몸무게(kg)", "174.2 / 78.6", "cm / kg", "ht wt", [174.2, 78.6]),
            ("키(cm) 및 몸무게(kg)", "174.2 / 78.6", "", "ht wt", [174.2, 78.6]),
            ("몸무게(kg) / 키(cm)", "78.6/174.2", "", "ht wt", [174.2, 78.6]),
            ("신장/체중", "174.2cm / 78.6kg", "cm/kg", "ht wt", [174.2, 78.6]),
            ("고혈압 (수축기/이완기)", "128 / 82 mmHg", "mmHg", "sbp dbp", [128, 82]),
            ("이완기/수축기", "82/128", "㎜Hg", "sbp dbp", [128, 82]),
            ("신장/체중", "174.2 / 78.6", "", "ht wt", None), ("신장/체중", "78.6/174.2", "kg/cm", "ht wt", None),
            ("측정값", "128/82", "mmHg", "sbp dbp", None), ("수축기/이완기", "128/82/70", "mmHg", "sbp dbp", None),
            ("수축기/이완기", "<128/82", "mmHg", "sbp dbp", None)]:
        got = read([dict(code=k, label=label, raw=raw, unit=unit) for k in codes.split()])
        check(got == (dict(zip(codes.split(), want)) if want else {}), (label, raw, unit, got))
    # 체질량지수를 몸무게라고 적어도 진짜 몸무게는 남는다.
    check(read([dict(code="wt", label="체중", raw="72.1", unit="kg"),
                dict(code="wt", label="체질량지수", raw="24.0", unit="kg/m²")]) == {"wt": 72.1})
    # 이번 결과의 열에서 읽은 값만 채운다.
    for columns, column, filled in [
            (["2024-10", "2026-11", "2022-09"], "2026-11", True), (["2024-10", "2026-11"], "2024-10", False),
            (["이번 결과", "지난 결과"], "이번 결과", True), (["이번 결과", "지난 결과"], "지난 결과", False),
            (["A", "B"], "A", False), (["2026-11", "2026-11"], "2026-11", False),
            (["2026-99", "2026-11"], "2026-11", False), (["2024-10 (과거)"], "2024-10 (과거)", False),
            (["검사결과", "판정"], "검사결과", True), (["검사결과", "판정"], "판정", False),
            (["2026-11", "2024-10", "참고치"], "2026-11", True), ([], "", True)]:
        check(bool(read([glu | dict(column=column)], columns)) == filled, (columns, column))
    # 여러 장은 한 번만 호출하고, 받은 순서대로 60초까지 기다린다.
    glu, uric, hb = (lambda v, k=k, u=u: dict(code=k, raw=v, unit=u)
                     for k, u in [("glu", "mg/dL"), ("uric", "mg/dL"), ("hb", "g/dL")])
    r, gemini = send([page([glu("99")], date="2026-11-03"), page([uric("6.1")], date="2026.11.3")])
    check(gemini.call_count == 1 and gemini.call_args.kwargs["timeout"] == 60)
    sent = json.loads(gemini.call_args.args[0].data)["contents"][0]["parts"]
    check([base64.b64decode(p["inlineData"]["data"])[3:4] for p in sent if "inlineData" in p] == [b"0", b"1"])
    none = dict(old=[], undated=[], unread=[], conflict=[])

    def merged(*pages):
        got = send(list(pages))[0].json()
        both = got.pop("with_undated")
        return got, both

    check(merged(page([glu("99")], date="2026-11-03"), page([uric("6.1")], date="2026.11.3"))[0]
          == none | dict(values={"glu": 99, "uric": 6.1}))
    # 지난 검사는 사진 순서와 상관없이 뺀다. 표의 열 날짜가 표 밖의 날짜보다 먼저다.
    check(merged(page([glu("96")], date="2025-11-03"), page([uric("6.1")], date="2026-11-03"))[0]
          == none | dict(values={"uric": 6.1}, old=[1]))
    check(merged(page([glu("99")], date="2026-11-03"), page([uric("6.1")], ["2025-11"], date="2026-11-03"))[0]
          == none | dict(values={"glu": 99}, old=[2]))
    check(merged(page([glu("99")], date="2026-11-03"), page([uric("6.1")], date="2026-11-24"))[0]["old"] == [1])
    check(merged(page([glu("99")], date="2026-11-03"), page([uric("6.1")], ["2026-11"]))[0]["old"] == [])
    # 날짜가 없거나 검사한 날인지 모르면 넣지 않고 묻는다.
    for date, label in [("", ""), ("2026-11-03", "발행일"), ("2026-11-03", "검진 판정일"), ("2026-11-03", "")]:
        got, both = merged(page([glu("99")], date="2026-11-03"), page([uric("6.1")], date=date, date_label=label))
        check(got == none | dict(values={"glu": 99}, undated=[2]), (date, label))
        check(both == dict(values={"glu": 99, "uric": 6.1}, conflict=[]))
    check(merged(page([glu("99")]), page([uric("6.1")]))[0] == none | dict(values={}, undated=[1, 2]))
    # 한 장이거나 읽은 쪽이 하나뿐이면 물을 것이 없다.
    check(merged(page([glu("99")]))[0] == none | dict(values={"glu": 99}))
    check(merged(page([glu("99")]), page([], []))[0] == none | dict(values={"glu": 99}, unread=[2]))
    # 같은 날인데 값이 다르면 비우고 알린다. 같으면 채운다.
    day = dict(date="2026-11-03")
    check(merged(page([glu("99"), hb("14")], **day), page([glu("98"), hb("14.0")], **day))[0]
          == none | dict(values={"hb": 14}, conflict=["glu"]))
    check(send([page([glu("99")])], photos=2)[0].status_code == 502)   # 쪽 수가 사진 수와 다르다
    # Gemini 과부하는 사진 탓으로 읽히지 않게 따로 알린다.
    for code, status, word in [(503, 503, "요청량이 많으니 다시 시도해 주세요"), (400, 502, "읽지 못했어요")]:
        with patch.object(photo_extract, "urlopen", side_effect=HTTPError("", code, "", {}, None)):
            r = post(jpg, "9")
        check(r.status_code == status and word in r.json()["error"], (code, r.status_code))
    with patch.object(photo_extract, "urlopen", side_effect=TimeoutError):
        r = post(jpg, "9")
    check(r.status_code == 504 and "1분" in r.json()["error"])
print(f"사진 API 검산 {ok}/{ok} 통과")

"""합성 입력과 가짜 Gemini 응답으로 사진에서 결과까지 검산한다."""
import io
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.index import app, photo_extract

sample = dict(age=35, male=1, fasted=True, diabetes=False, pregnant=False, menstruating=False,
              glu=102, ast=28, alt=35, hb=15.2, crea=0.98, upro=0, sbp=125, dbp=82, ht=175,
              wt=78, wc=86, hba1c=None, uric=None, acr=None)

with TestClient(app) as client, patch.dict(os.environ, GEMINI_API_KEY=""):
    def predict(**overrides):
        return client.post("/api/photo/predict", json=sample | overrides)

    assert client.get("/photo.html").status_code == 200
    assert not client.get("/api/photo/fields").json()["enabled"]
    result = predict().json()
    print(result)
    assert set(result) == {"hba1c", "uric", "acr"}
    assert all(0 < v["probability"] < 1 for v in result.values())
    for bad in [dict(age=18), dict(pregnant=True), dict(upro=3), dict(glu=None), dict(fasted=1),
                dict(crea=0), dict(male=True), dict(dbp=130), dict(uric=-1), dict(extra=1)]:
        assert predict(**bad).status_code == 422
    for condition in [dict(glu=110), dict(fasted=False), dict(diabetes=True)]:
        assert "reason" in predict(**condition).json()["hba1c"]
    assert "reason" in predict(menstruating=True).json()["acr"]
    assert predict(uric=6.2).json()["uric"] == {"measured": 6.2}
    # 70세 이상 여성은 요산 확률만 숨긴다. 실측값과 나머지 두 항목은 그대로다.
    for age, male, hidden in [(69, 0, False), (70, 0, True), (83, 0, True), (70, 1, False)]:
        r = predict(age=age, male=male).json()
        assert set(r["uric"]) == ({"reason"} if hidden else {"probability"})
        assert "probability" in r["hba1c"] and "probability" in r["acr"]
    assert predict(age=70, male=0, uric=6.2).json()["uric"] == {"measured": 6.2}
    # 학습 자료의 80은 "80세 이상 전부"다 — D-050.
    assert predict(age=79).json() != predict(age=80).json()
    assert predict(age=80).json() == predict(age=83).json() == predict(age=120).json()
    path = "/api/photo/extract"
    assert client.post(path).status_code == 503
    os.environ["GEMINI_API_KEY"] = "mock"
    assert client.post(path).status_code == 400
    headers = {"content-type": "image/jpeg", "x-photo-consent": "yes"}
    assert client.post(path, headers=headers, content=b"bad").status_code == 400
    assert client.post(path, headers=headers, content=b"x"*3000001).status_code == 413
    rows = [dict(code=k, value=v, unit=u) for k, v, u in [
        ("glu", "99", "mg/dL"), ("upro", "±", ""), ("hb", "132", "g/L"),
        ("acr", "<3", "mg/g"), ("ast", "20", "U/L"), ("ast", "21", "U/L")]]
    reply = {"candidates": [{"content": {"parts": [{"text": json.dumps(rows)}]}}]}
    with patch.object(photo_extract, "urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
        r = client.post(path, headers=headers, content=b"\xff\xd8\xfftest\xff\xd9")
        assert r.json() == {"glu": 99, "upro": 1}
    # 같은 뜻의 다른 표기만 받는다. 환산이 필요한 단위와 목록에 없는 표기는 비운다(None).
    for code, value, unit, expected in [
            ("glu", "98", "㎎/dL", 98), ("glu", "98", "㎎/㎗", 98), ("sbp", "120", "㎜Hg", 120),
            ("ht", "175", "㎝", 175), ("wt", "78", "㎏", 78),
            ("ast", "28", "IU/L", 28), ("alt", "35", "IU/ℓ", 35), ("glu", "98", "IU/L", None),
            ("glu", "5.4", "mmol/L", None), ("glu", "10²", "mg/dL", None),
            ("upro", "음성(-)", "", 0), ("upro", "음성 (−)", "", 0), ("upro", "약양성(±)", "", 1),
            ("upro", "±", "", 1), ("upro", "+", "", 2), ("upro", "+1", "", 2), ("upro", "＋１", "", 2),
            ("upro", "양성(+1)", "", 2), ("upro", "음성(+)", "", None), ("upro", "+-", "", None)]:
        text = json.dumps([dict(code=code, value=value, unit=unit)])
        reply = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
        with patch.object(photo_extract, "urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
            got = client.post(path, headers=headers, content=b"\xff\xd8\xfftest\xff\xd9").json()
        assert got == ({} if expected is None else {code: expected}), (code, value, unit, got)
    with patch.object(photo_extract, "urlopen", side_effect=TimeoutError):
        assert client.post(path, headers=headers, content=b"\xff\xd8\xfftest\xff\xd9").status_code == 502
print("사진 API 검산 통과")

"""검진표의 원 단위 입력을 확인하고 사진용 B 모델을 실행한다."""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from app_input import URIC_HIDE_AGE
from model import AGE_CAP

# 오타를 걸러내기 위한 입력 범위이며 정상 범위가 아니다.
FIELDS = {
    "glu": ("공복혈당", "mg/dL", 1, 1500),
    "ast": ("AST", "U/L", 0.1, 20000),
    "alt": ("ALT", "U/L", 0.1, 20000),
    "hb": ("혈색소", "g/dL", 0.1, 30),
    "crea": ("혈청 크레아티닌", "mg/dL", 0.01, 50),
    "upro": ("요단백", "", 0, 2),
    "sbp": ("수축기 혈압", "mmHg", 30, 350),
    "dbp": ("이완기 혈압", "mmHg", 10, 250),
    "ht": ("키", "cm", 70, 250),
    "wt": ("몸무게", "kg", 15, 400),
    "wc": ("허리둘레", "cm", 30, 250),
    "hba1c": ("당화혈색소", "%", 1, 30),
    "uric": ("혈청 요산", "mg/dL", 0, 50),
    "acr": ("소변 알부민/크레아티닌비", "mg/g", 0, 100000),
}
TARGETS = ("hba1c", "uric", "acr")
QUESTIONS = {"pregnant", "fasted", "diabetes", "menstruating"}


def valid(value, low, high):
    return type(value) in (int, float) and low <= value <= high


@lru_cache(maxsize=3)
def session(target):
    path = Path(__file__).resolve().parents[1] / "models" / f"photo_{target}_v1.onnx"
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def predict(d):
    if set(d) != set(FIELDS) | QUESTIONS | {"age", "male"}:
        raise ValueError("입력 항목을 확인해 주세요.")
    if type(d["age"]) is not int or not 19 <= d["age"] <= 120:
        raise ValueError("검사 당시 만 19세 이상 성인만 이용할 수 있어요.")
    if type(d["male"]) is not int or d["male"] not in (0, 1):
        raise ValueError("성별을 확인해 주세요.")
    if any(type(d[k]) is not bool for k in QUESTIONS) or d["pregnant"]:
        raise ValueError("검사 당시 임신 중이 아니었는지 확인해 주세요.")
    # 원자료가 80에서 잘려 있다 — D-050. 막지 않고 80으로 넣는다.
    x = {"age": min(d["age"], AGE_CAP), "male": d["male"]}
    for k, (name, unit, low, high) in FIELDS.items():
        v = d[k]
        if k in TARGETS and v is None:
            continue
        if not valid(v, low, high) or (k == "upro" and type(v) is not int):
            raise ValueError(f"{name} 입력값과 단위({unit})를 확인해 주세요.")
        if k not in TARGETS:
            x[k] = math.log(v) if k in ("ast", "alt", "crea") else v
    if d["sbp"] <= d["dbp"]:
        raise ValueError("수축기와 이완기 혈압을 확인해 주세요.")
    feed = {k: np.array([[v]], dtype=np.float32) for k, v in x.items()}
    out = {}
    for k in TARGETS:
        if d[k] is not None:
            out[k] = {"measured": d[k]}
        elif k == "hba1c" and (not d["fasted"] or d["glu"] >= 110 or d["diabetes"]):
            out[k] = {"reason": "8시간 이상 공복, 공복혈당 110 미만이며 당뇨 진단·치료 이력이 없을 때만 추정해요."}
        elif k == "uric" and d["male"] == 0 and d["age"] >= URIC_HIDE_AGE:
            out[k] = {"reason": "이 연령대 여성에서는 모델이 고요산혈증 가능성을 실제보다 낮게 추정하는 경향이 있어, 개인별 확률을 표시하지 않아요."}
        elif k == "acr" and d["menstruating"]:
            out[k] = {"reason": "검사 당시 생리 중이면 추정하지 않아요."}
        else:
            p = float(session(k).run(None, feed)[1][0, 1])
            if not 0 <= p <= 1:
                raise RuntimeError("잘못된 확률")
            out[k] = {"probability": p}
    return out

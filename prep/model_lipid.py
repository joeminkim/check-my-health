"""이상지질혈증 모델 — 저장할 것. **`model.py` 의 기계를 그대로 쓴다.**

바뀌는 것은 셋뿐이다.
  · 코호트  `data_lipid.load_cohort()` — 12시간 공복·네 축 모두 측정·진단과 약 제외
  · 입력    당뇨 11칸에서 **이상지질 진단·약 둘을 뺀 9칸**. 그 둘은 이 타깃의 정답이다
  · 이름    `lipid_risk_v1`

모델·전처리·메타데이터 규약은 한 글자도 다르지 않다 — `model.py` 의 `make()`·
`save()`·`export_onnx()` 를 인자만 바꿔 부른다. **복사하지 않는다.** 메타데이터의
검산용 기대 확률이 `load()` 의 재현 판정 근거이므로, 두 벌이 되면 한쪽만 헐거워진다.

성적은 이 모델의 것이 아니다 — 전원을 보고 학습했다. 교차검증 숫자는
`eda/07_lipid.py` 에 있다.

실행:  python3 prep/model_lipid.py        학습·저장하고 ONNX 까지 내보낸다
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import features as F                                          # noqa: E402
import model as M                                             # noqa: E402

NAME = "lipid_risk_v1"

# 이상지질 진단·약을 뺀 9칸. **당뇨의 '9개'(음주 두 문항을 뺀 것)와는 다른 9개다.**
NINE = [c for c in M.ELEVEN if c not in ("dyslip_dx", "dyslip_med")]

# 이 모델을 결정하는 파일 셋. 둘이 더 들어간다.
#   data_lipid.py  — 정답과 대상자를 만든다 (data.py 도 남는다. 원자료 읽기를 거기서 쓴다)
#   model_lipid.py — **이 파일.** 입력 아홉 칸과 코호트 조립을 여기서 정한다.
#     빠뜨리면 "무엇으로 만들었나" 에서 입력 목록이 통째로 빠진다 (코덱스 지적, 12-19).
CODE = M.CODE + ["prep/data_lipid.py", "prep/model_lipid.py"]
SCORES_AT = "eda/07_lipid.py"

# 체질량지수가 빈 109명을 뺀 뒤의 수. 자료가 바뀌면 여기서 멈춘다.
EXPECT = (6982, 1963)


def cohort():
    """학습 표본 6,982명. 체질량지수가 빈 109명은 제외한다 — 당뇨와 같은 처리(D-047)."""
    import data_lipid as L                 # 원자료를 읽는다. 학습·검산 전용

    ch, y = L.load_cohort()
    y = np.asarray(y)
    X = F.build(ch)
    keep = X["bmi"].notna().values
    X, y = X[keep].reset_index(drop=True), y[keep]
    if (len(X), int(y.sum())) != EXPECT:
        raise RuntimeError(f"{len(X)}명 · 양성 {int(y.sum())}명 — "
                           f"{EXPECT[0]}명 · 양성 {EXPECT[1]}명 이어야 한다")
    M.check_inputs(X)                      # 범위·결측·보기 확인은 타깃과 무관하다
    return X, y


def save():
    return M.save(NAME, NINE, cohort_fn=cohort, code=CODE, scores_at=SCORES_AT)


def export_onnx():
    return M.export_onnx(NAME)


if __name__ == "__main__":
    import json

    pipe, meta = save()
    path, blob = export_onnx()

    # 내보낸 ONNX 가 저장된 기대 확률을 재현하는지 바로 본다. 여기서 안 보면
    # 어긋난 채로 배포까지 간다.
    got = M.onnx_predict(path, M.check_rows(NINE), NINE)
    off = M.verify_probabilities(got, meta["검산용 기대 확률"], len(got), 1e-6, NAME)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\nONNX {path.name} · {len(blob)/1024:.0f} KB · joblib 과 {off:.1e} 차이")

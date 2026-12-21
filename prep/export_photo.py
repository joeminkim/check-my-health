"""개발 자료로 B를 학습하고 각 대상의 전 행에서 sklearn과 ONNX 확률을 대조한다."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

import photo_data as data
import photo_model


def main():
    d = data.load()
    cols = data.INPUTS["B"]
    for target in data.TARGETS:
        _, x, y, _, _ = data.cohort(target, d)
        x = x[cols]
        model = photo_model.make(cols).fit(x, y)
        blob = convert_sklearn(model, initial_types=[(k, FloatTensorType([None, 1])) for k in cols],
                               options={id(model[-1]): {"zipmap": False}}, target_opset=17).SerializeToString()
        session = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
        feed = {k: x[[k]].to_numpy(dtype=np.float32) for k in cols}
        prob = session.run(None, feed)[1][:, 1]
        error = np.max(np.abs(model.predict_proba(x)[:, 1] - prob))
        if not error < 1e-6:
            raise RuntimeError((target, error))
        print(target, len(x), error)
        (Path(__file__).resolve().parents[1] / "models" / f"photo_{target}_v1.onnx").write_bytes(blob)


if __name__ == "__main__":
    main()

"""Export the released SeqAE to ONNX and check it against the PyTorch model.

    python scripts/export_onnx.py --model models_v2

Needs `onnx`; the numeric check also uses `onnxruntime` when it is installed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amtead.inference import Detector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models_v2")
    a = ap.parse_args()
    import onnx

    det = Detector.load(a.model)
    seq = det.models["SeqAE"].net.eval()
    path = os.path.join(a.model, "SeqAE.onnx")
    ex = torch.zeros(1, seq.L, 3)
    torch.onnx.export(seq, ex, path, input_names=["window"], output_names=["reconstruction"],
                      dynamic_axes={"window": {0: "n"}, "reconstruction": {0: "n"}}, opset_version=17)
    m = onnx.load(path)
    onnx.checker.check_model(m)
    out = {"onnx": "exported", "opset": 17, "checker": "passed"}
    try:
        import onnxruntime as ort
        x = np.random.default_rng(0).standard_normal((64, seq.L, 3)).astype(np.float32)
        y_ort = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"window": x})[0]
        with torch.no_grad():
            y_pt = seq(torch.from_numpy(x)).numpy()
        out["max_abs_diff_vs_torch"] = float(np.max(np.abs(y_ort - y_pt)))
    except ImportError:
        out["runtime_check"] = "skipped (onnxruntime not installed)"
    rp = os.path.join(a.model, "report.json")
    rep = json.load(open(rp))
    rep["onnx"] = out
    json.dump(rep, open(rp, "w"), indent=1, default=float)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

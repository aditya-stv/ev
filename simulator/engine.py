"""
AMTEAD Simulation Engine
========================
Runs the trained pipeline live on every 25-sample HPC window:

  window (25x3) -> 48 features -> StandardScaler -> Deep SVDD  -+
                                                 -> CAE        -+-> fusion -> confidence -> tier

Normalisation bounds come from the evaluated test batch (see
build_real_dataset.py), so live scores are identical to the paper's
evaluation and the session confusion matrix converges to Table III.
"""

import sys
import time
import pickle
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

SIM_DIR = Path(__file__).resolve().parent
CODE_DIR = SIM_DIR.parent / "legacy"
if not (CODE_DIR / "advanced_features.py").exists():  # v1 model code lives in legacy/
    CODE_DIR = SIM_DIR.parent
for p in (str(CODE_DIR), str(SIM_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from advanced_features import AdvancedFeatureExtractor  # noqa: F401  (needed for unpickling)
from deep_svdd_advanced import DeepSVDD  # noqa: F401
from contractive_ae import ContractiveAE  # noqa: F401
import amtead_core as core


class AMTEADEngine:
    def __init__(self, bounds: dict, model_path: Path = None):
        model_path = Path(model_path or CODE_DIR / "models_best" / "amtead_ensemble.pkl")
        with open(model_path, "rb") as f:
            pkg = pickle.load(f)
        self.deep_svdd = pkg["deep_svdd"]
        self.cae = pkg["cae"]
        self.scaler = pkg["scaler"]
        self.feature_extractor = pkg["feature_extractor"]
        self.bounds = bounds
        self.tau = float(bounds["threshold"])
        self.w_svdd = float(bounds["w_svdd"])
        self.w_cae = float(bounds["w_cae"])
        print(f"[AMTEAD Engine] Loaded {model_path.name}: w_svdd={self.w_svdd}, w_cae={self.w_cae}, tau={self.tau:.6f}")

    def infer(self, window: np.ndarray) -> dict:
        """Full inference on one (25, 3) window [cycles, instructions, branches]."""
        stages = {}
        t0 = time.perf_counter()
        features = self.feature_extractor.extract_features(window)
        t1 = time.perf_counter()
        x = self.scaler.transform(features.reshape(1, -1))
        t2 = time.perf_counter()
        svdd_raw = float(self.deep_svdd.decision_function(x)[0])
        t3 = time.perf_counter()
        cae_raw = float(self.cae.decision_function(x)[0])
        t4 = time.perf_counter()

        b = self.bounds
        svdd_norm = float(core.normalise(svdd_raw, b["svdd_min"], b["svdd_max"]))
        cae_norm = float(core.normalise(cae_raw, b["cae_min"], b["cae_max"]))
        score = float(core.fuse(svdd_norm, cae_norm, self.w_svdd, self.w_cae))
        mit = core.mitigate(score, self.tau)
        t5 = time.perf_counter()

        stages = {
            "features": (t1 - t0) * 1e3,
            "scaler": (t2 - t1) * 1e3,
            "svdd": (t3 - t2) * 1e3,
            "cae": (t4 - t3) * 1e3,
            "fusion": (t5 - t4) * 1e3,
        }
        return {
            "features_48": [float(v) for v in features],
            "features_scaled": [float(v) for v in x[0]],
            "svdd_raw": svdd_raw,
            "cae_raw": cae_raw,
            "svdd_norm": svdd_norm,
            "cae_norm": cae_norm,
            "ensemble_score": score,
            "threshold": self.tau,
            "pred_label": int(score > self.tau),
            **mit,
            "latency_ms": (t5 - t0) * 1e3,
            "stage_latency_ms": stages,
        }

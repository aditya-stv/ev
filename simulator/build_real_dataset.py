"""
Build Real CICEV2023 Test Package for Simulator
===============================================
Re-creates the exact 1,188-sequence test split used in the paper
(code/main_final_ensemble.py: same windowing, same two-stage stratified
split with random_state=42), scores it with the trained AMTEAD
Deep SVDD + Contractive AE ensemble and stores everything the simulator
needs. No metric in the package is hard-coded: all are computed here.

PROTOCOL NOTE (rework v2). The v1 paper min-max normalised component scores over
the evaluated *test batch*, which uses test-set statistics at inference time and
cannot be done on a live stream. This builder now freezes the normalisation
bounds on the validation split, exactly as a deployed model must. With frozen
bounds the same model scores 88.38 % accuracy / 78.62 % TPR / 1.85 % FPR on this
split (the paper's 93.94 % needs the test-batch bounds). The split itself is the
v1 random window split, which shares samples between train and test windows;
see AUDIT.md and the v2 evaluation for leakage-free numbers.
"""

import sys
import glob
import json
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, average_precision_score

warnings.filterwarnings("ignore")

SIM_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SIM_DIR.parent
CODE_DIR = WORKSPACE_ROOT / "legacy"
if not (CODE_DIR / "advanced_features.py").exists():  # v1 model code lives in legacy/
    CODE_DIR = WORKSPACE_ROOT
for p in (str(CODE_DIR), str(SIM_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from advanced_features import AdvancedFeatureExtractor  # noqa: F401  (needed for unpickling)
from deep_svdd_advanced import DeepSVDD  # noqa: F401
from contractive_ae import ContractiveAE  # noqa: F401
import amtead_core as core

CACHE_DIR = Path.home() / ".cache" / "kagglehub" / "datasets" / "agungpambudi" / \
    "secure-intrusion-detection-ddos-attacks-profiling" / "versions" / "5"


def load_sequences():
    files = sorted(glob.glob(str(CACHE_DIR / "**" / "STAT.json"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No STAT.json files under {CACHE_DIR} (download via kagglehub first)")
    print(f"  Found {len(files)} STAT.json files.")

    samples = []
    for fpath in files:
        with open(fpath, "r") as f:
            data = json.load(f)
        for sid, metrics_dict in data.items():
            if not isinstance(metrics_dict, dict):
                continue
            for metric_name, attack_normal_dict in metrics_dict.items():
                if not isinstance(attack_normal_dict, dict):
                    continue
                for category, values_dict in attack_normal_dict.items():
                    if isinstance(values_dict, dict) and isinstance(values_dict.get("data_point"), list):
                        label = 1 if "attack" in category.lower() else 0
                        for dp in values_dict["data_point"]:
                            if isinstance(dp, (int, float)):
                                samples.append({"metric": metric_name, "value": float(dp),
                                                "label": label, "sid": sid})
    df = pd.DataFrame(samples)
    print(f"  Extracted {len(df):,} data points.")

    sequences = []
    for (sid, label), group in df.groupby(["sid", "label"]):
        pivot = {}
        for metric, value in zip(group["metric"], group["value"]):
            pivot.setdefault(metric, []).append(value)
        max_len = min(len(next(iter(pivot.values()))), 2500)
        for i in range(25, max_len, 5):
            cols = [pivot[m][i - 25:i] for m in ("cycles", "instructions", "branch") if m in pivot]
            if len(cols) == 3 and all(len(c) == 25 for c in cols):
                sequences.append({"data": np.column_stack(cols), "label": label, "sid": sid, "window_idx": i})
    return sequences


def main():
    print("[1/5] Loading trained ensemble model...")
    with open(CODE_DIR / "models_best" / "amtead_ensemble.pkl", "rb") as f:
        pkg = pickle.load(f)
    svdd, cae, scaler, fe, cfg = pkg["deep_svdd"], pkg["cae"], pkg["scaler"], pkg["feature_extractor"], pkg["best_config"]
    tau, w_svdd, w_cae = float(cfg["threshold"]), float(cfg["w_svdd"]), float(cfg["w_cae"])

    print("[2/5] Reading CICEV2023 and constructing 25-sample windows (stride 5)...")
    sequences = load_sequences()
    print(f"  Constructed {len(sequences):,} sequences.")

    print("[3/5] Extracting 48 features and reproducing the paper's split...")
    X = np.array([fe.extract_features(s["data"]) for s in sequences])
    y = np.array([s["label"] for s in sequences])
    idx = np.arange(len(sequences))
    X_temp, X_test, y_temp, y_test, idx_temp, idx_test = train_test_split(
        X, y, idx, test_size=0.3, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.3, random_state=42, stratify=y_temp)
    split = {"total": len(sequences), "train": len(X_train), "train_normal": int((y_train == 0).sum()),
             "val": len(X_val), "test": len(X_test)}
    print(f"  {split}")

    print("[4/5] Scoring test split with bounds frozen on the validation split...")
    X_val_scaled = scaler.transform(X_val)
    sv_val, ca_val = svdd.decision_function(X_val_scaled), cae.decision_function(X_val_scaled)
    X_test_scaled = scaler.transform(X_test)
    svdd_raw = svdd.decision_function(X_test_scaled)
    cae_raw = cae.decision_function(X_test_scaled)
    bounds = {"svdd_min": float(sv_val.min()), "svdd_max": float(sv_val.max()),
              "cae_min": float(ca_val.min()), "cae_max": float(ca_val.max()),
              "threshold": tau, "w_svdd": w_svdd, "w_cae": w_cae,
              "normalisation": "min-max bounds frozen on the validation split (deployable)",
              "protocol_note": "v1 model on the v1 random window split (train/test windows overlap). "
                               "Bounds frozen on validation data. Leakage-free v2 results: see README."}
    svdd_n = core.normalise(svdd_raw, bounds["svdd_min"], bounds["svdd_max"])
    cae_n = core.normalise(cae_raw, bounds["cae_min"], bounds["cae_max"])
    ens = core.fuse(svdd_n, cae_n, w_svdd, w_cae)
    y_pred = (ens > tau).astype(int)

    print("[5/5] Assembling records and measuring end-to-end latency...")
    records, latencies = [], []
    for i, orig in enumerate(idx_test):
        s = sequences[orig]
        t0 = time.perf_counter()
        x = scaler.transform(fe.extract_features(s["data"]).reshape(1, -1))
        svdd.decision_function(x)
        cae.decision_function(x)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        mit = core.mitigate(float(ens[i]), tau)
        true_label, pred_label = int(s["label"]), int(y_pred[i])
        records.append({
            "seq_id": f"{s['sid']}_W{s['window_idx']}",
            "station_id": s["sid"],
            "station_role": core.station_role(s["sid"]),
            "window_idx": int(s["window_idx"]),
            "true_label": true_label,
            "pred_label": pred_label,
            "is_correct": true_label == pred_label,
            "raw_signal": {
                "cycles": [float(v) for v in s["data"][:, 0]],
                "instructions": [float(v) for v in s["data"][:, 1]],
                "branches": [float(v) for v in s["data"][:, 2]],
            },
            "features_48": [float(v) for v in X_test[i]],
            "svdd_raw": float(svdd_raw[i]),
            "cae_raw": float(cae_raw[i]),
            "svdd_norm": float(svdd_n[i]),
            "cae_norm": float(cae_n[i]),
            "ensemble_score": float(ens[i]),
            "threshold": tau,
            **mit,
            "latency_ms": round(latencies[-1], 3),
        })

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    tiers_by_class = {cls: {t: 0 for t in core.TIERS} for cls in ("normal", "attack")}
    for r in records:
        tiers_by_class["attack" if r["true_label"] else "normal"][r["mitigation_action"]] += 1
    fpr_c, tpr_c, _ = roc_curve(y_test, ens)
    keep = np.unique(np.linspace(0, len(fpr_c) - 1, 120).astype(int))

    lat = np.array(latencies)
    overall = {
        "total_test_samples": len(records),
        "normal_samples": int((y_test == 0).sum()),
        "attack_samples": int((y_test == 1).sum()),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / len(records),
        "attack_recall": tp / (tp + fn),
        "normal_recall": tn / (tn + fp),
        "precision": tp / (tp + fp),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "false_positive_rate": fp / (tn + fp),
        "roc_auc": float(roc_auc_score(y_test, ens)),
        "roc_auc_svdd": float(roc_auc_score(y_test, svdd_raw)),
        "roc_auc_cae": float(roc_auc_score(y_test, cae_raw)),
        "average_precision": float(average_precision_score(y_test, ens)),
        "roc_curve": {"fpr": fpr_c[keep].tolist(), "tpr": tpr_c[keep].tolist()},
        "tiers_by_class": tiers_by_class,
        "latency_ms_mean": float(lat.mean()),
        "latency_ms_p99": float(np.percentile(lat, 99)),
        "split": split,
    }

    package = {
        "records": records,
        "bounds": bounds,
        "feature_names": core.FEATURE_NAMES,
        "feature_categories": core.FEATURE_CATEGORIES,
        "overall_stats": overall,
        "model_config": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in cfg.items()},
    }
    out_file = SIM_DIR / "data" / "cicev_test_package.pkl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "wb") as f:
        pickle.dump(package, f)

    print(f"\n  Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"  Accuracy {overall['accuracy']*100:.2f}% | TPR {overall['attack_recall']*100:.2f}% | "
          f"TNR {overall['normal_recall']*100:.2f}% | Precision {overall['precision']*100:.2f}% | "
          f"FPR {overall['false_positive_rate']*100:.2f}% | AUC {overall['roc_auc']:.4f}")
    print(f"  Tiers: {tiers_by_class}")
    print(f"  Latency mean {lat.mean():.1f} ms, p99 {np.percentile(lat, 99):.1f} ms")
    print(f"Saved {len(records)} sequences to {out_file}")


if __name__ == "__main__":
    main()

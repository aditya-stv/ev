"""AMTEAD-v2 production entry point.

Scores hardware-performance-counter windows with the frozen detector saved by
``scripts/train_detector.py``. Every constant (scalers, standardisers, per-host thresholds, CUSUM
limit) is loaded from ``models_v2/config.json``; nothing is computed from the data being scored.

Usage
-----
    # score a CSV with columns host,cycles,instructions,branch (rows in time order per host)
    python amtead_production.py score samples.csv --model models_v2

    # replay one CICEV2023 trace through the streaming decision logic
    python amtead_production.py replay --model models_v2 --trace 0

The v1 implementation (pickled DeepSVDD + CAE with test-batch normalisation) is kept in git history
at tag ``v0-as-audited``.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from amtead.inference import Detector

TIERS = ["ALLOW", "MONITOR", "THROTTLE_25", "THROTTLE_75", "BLOCK"]
L, STRIDE = 25, 5


def stream(det: Detector, data: np.ndarray, host: str):
    """Yield one decision every STRIDE samples once L samples are available."""
    for end in range(L, len(data) + 1, STRIDE):
        d = det.step(data[end - L:end], host)
        d["sample"] = end
        d["action"] = TIERS[d["tier"]]
        yield d


def cmd_score(a):
    import pandas as pd
    det = Detector.load(a.model)
    df = pd.read_csv(a.csv)
    cols = ["cycles", "instructions", "branch"]
    out = []
    for host, g in df.groupby("host", sort=False):
        for d in stream(det, g[cols].to_numpy(float), str(host)):
            out.append({"host": host, **d})
    json.dump(out, sys.stdout, indent=1, default=float)


def cmd_replay(a):
    from amtead.data.cicev2023 import load_traces
    det = Detector.load(a.model)
    traces, _ = load_traces()
    t = traces[a.trace]
    print(f"trace {t.trace_id}  label={'attack' if t.label else 'normal'}  host={t.host}")
    n_alarm = 0
    for d in stream(det, t.data, t.host):
        n_alarm += d["alarm"]
        if d["sample"] % (STRIDE * 40) == 0:
            print(f"  sample {d['sample']:6d}  z={d['score']:+.2f}  thr={d['threshold']:.2f}  "
                  f"cusum={d['cusum']:.1f}  tier={TIERS[d['tier']]}  alarm={d['alarm']}")
    print(f"windows with CUSUM alarm: {n_alarm}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("csv")
    s.add_argument("--model", default="models_v2")
    r = sub.add_parser("replay")
    r.add_argument("--model", default="models_v2")
    r.add_argument("--trace", type=int, default=0)
    a = ap.parse_args()
    {"score": cmd_score, "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    main()

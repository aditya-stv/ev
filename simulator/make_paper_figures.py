"""
Regenerate the paper's ROC and mitigation figures from the evaluated test
package (data/cicev_test_package.pkl), so figures, tables and simulator agree.
Output: code/latex/figures/{RESEARCH_roc_curve, attack_traffic_mitigation,
normal_traffic_mitigation, mitigation_comparison_comprehensive}.png
"""

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

import amtead_core as core

SIM_DIR = Path(__file__).resolve().parent
CODE_DIR = SIM_DIR.parent / "legacy"
if not (CODE_DIR / "advanced_features.py").exists():  # v1 model code lives in legacy/
    CODE_DIR = SIM_DIR.parent
FIG_DIR = CODE_DIR / "latex" / "figures"

TIER_COLORS = {"ALLOW": "#2e8b57", "MONITOR": "#d4a017", "THROTTLE_25": "#e07b24",
               "THROTTLE_75": "#d1492e", "BLOCK": "#a8201a"}
TIER_LABELS = {"ALLOW": "ALLOW", "MONITOR": "MONITOR", "THROTTLE_25": "THROTTLE\n25%",
               "THROTTLE_75": "THROTTLE\n75%", "BLOCK": "BLOCK"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.3, "grid.linestyle": "--", "savefig.dpi": 300, "savefig.bbox": "tight",
})


def tier_bars(ax, counts, total, title):
    tiers = core.TIERS
    vals = [counts[t] for t in tiers]
    bars = ax.bar(range(5), vals, color=[TIER_COLORS[t] for t in tiers], edgecolor="black", linewidth=0.8, width=0.7)
    ax.set_xticks(range(5), [TIER_LABELS[t] for t in tiers], fontsize=9)
    ax.set_ylabel("Number of sequences")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(vals) * 1.18)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.015,
                f"{v}\n({100 * v / total:.1f}%)", ha="center", va="bottom", fontsize=9.5)


def main():
    with open(SIM_DIR / "data" / "cicev_test_package.pkl", "rb") as f:
        pkg = pickle.load(f)
    st = pkg["overall_stats"]
    recs = pkg["records"]
    tb = st["tiers_by_class"]
    n_att, n_nor = st["attack_samples"], st["normal_samples"]

    # ROC
    y = np.array([r["true_label"] for r in recs])
    s = np.array([r["ensemble_score"] for r in recs])
    fpr, tpr, _ = roc_curve(y, s)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#1f4e8c", lw=2, label=f"AMTEAD ensemble (AUC = {st['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    op = (st["false_positive_rate"], st["attack_recall"])
    ax.plot(*op, "o", ms=8, color="#a8201a", zorder=5,
            label=f"Operating point τ (TPR {op[1]*100:.2f}%, FPR {op[0]*100:.2f}%)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curve, CICEV2023 test set (n = {len(recs)})")
    ax.legend(loc="lower right", fontsize=9)
    inset = ax.inset_axes([0.42, 0.32, 0.5, 0.38])
    inset.plot(fpr, tpr, color="#1f4e8c", lw=1.8)
    inset.plot(*op, "o", ms=6, color="#a8201a")
    inset.set_xlim(0, 0.15); inset.set_ylim(0.7, 1.0)
    inset.text(0.97, 0.06, "zoom: FPR ≤ 0.15", transform=inset.transAxes, ha="right", fontsize=8.5)
    inset.tick_params(labelsize=8)
    fig.savefig(FIG_DIR / "RESEARCH_roc_curve.png"); plt.close(fig)

    # Attack mitigation
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    tier_bars(ax, tb["attack"], n_att,
              f"Mitigation of attack traffic (n = {n_att}; detected {st['tp']}, missed {st['fn']})")
    fig.savefig(FIG_DIR / "attack_traffic_mitigation.png"); plt.close(fig)

    # Normal mitigation
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    tier_bars(ax, tb["normal"], n_nor,
              f"Mitigation of normal traffic (n = {n_nor}; allowed {st['tn']}, false positives {st['fp']})")
    fig.savefig(FIG_DIR / "normal_traffic_mitigation.png"); plt.close(fig)

    # Comprehensive comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    tier_bars(axes[0], tb["normal"], n_nor, f"(a) Normal traffic (n = {n_nor})")
    tier_bars(axes[1], tb["attack"], n_att, f"(b) Attack traffic (n = {n_att})")
    ymax = max(max(tb["normal"].values()), max(tb["attack"].values())) * 1.18
    for a in axes:
        a.set_ylim(0, ymax)
    axes[1].set_ylabel("")
    fig.suptitle(f"Graduated mitigation by traffic class  ·  accuracy {st['accuracy']*100:.2f}%, "
                 f"detection {st['attack_recall']*100:.2f}%, FPR {st['false_positive_rate']*100:.2f}%", y=1.02)
    fig.savefig(FIG_DIR / "mitigation_comparison_comprehensive.png"); plt.close(fig)
    print("Figures written to", FIG_DIR)


if __name__ == "__main__":
    main()

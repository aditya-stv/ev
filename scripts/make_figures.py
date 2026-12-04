"""Paper figures (PDF + PNG) from results/ and the dataset. Run after the benchmark and Phase 4."""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

# Categorical slots in fixed order (validated reference palette, light mode)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)
    print("wrote", name)


def fig_drift():
    from amtead.data.cicev2023 import load_traces
    traces, _ = load_traces()
    q = np.linspace(0, 1, 11)
    groups = {}
    for t in traces:
        x = t.data[:, 0]
        n = len(x)
        med = np.array([np.median(x[int(a * n):int(b * n)]) for a, b in zip(q[:-1], q[1:])])
        groups.setdefault((t.gaussian, t.label), []).append(med / np.median(x))
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    labels = {("Gaussian_Off", 0): "Normal, Gaussian off", ("Gaussian_On", 0): "Normal, Gaussian on",
              ("Gaussian_Off", 1): "Attack, Gaussian off", ("Gaussian_On", 1): "Attack, Gaussian on"}
    for i, k in enumerate(labels):
        m = np.median(np.array(groups[k]), 0)
        ax.plot((q[:-1] + q[1:]) / 2 * 100, m, lw=2, color=C[i], marker="o", ms=3, label=labels[k])
    ax.set_xlabel("Position in trace (%)")
    ax.set_ylabel("Median cycles / trace median")
    ax.legend(fontsize=6.5, loc="upper left")
    save(fig, "drift")


def fig_protocols():
    rows = json.load(open(os.path.join(RES, "benchmark_per_host.json")))
    p2 = os.path.join(RES, "part2", "benchmark_per_host.json")
    if os.path.exists(p2):
        rows += json.load(open(p2))
    D = pd.DataFrame(rows)
    methods = ["IsolationForest", "LOF", "v1-architecture (CAE+DeepSVDD)", "AMTEAD-v2",
               "AMTEAD-v2-SAD (semi-sup.)", "XGBoost (sup.)"]
    names = ["Isolation Forest", "LOF", "v1 architecture", "AMTEAD-v2", "AMTEAD-v2 + 200 labels", "XGBoost (sup.)"]
    protos = ["blocked_all", "loato", "gaussian_holdout", "loho", "chrono_all"]
    pn = ["Blocked", "LOATO\n(zero-day)", "Gaussian\nhold-out", "LOHO\n(new host)", "Chrono."]
    A = D.groupby(["protocol", "method", "seed"])["auroc"].mean().reset_index() \
         .groupby(["protocol", "method"])["auroc"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    w = 0.13
    for i, (m, nm) in enumerate(zip(methods, names)):
        mu = [A.loc[(p, m), "mean"] if (p, m) in A.index else np.nan for p in protos]
        sd = [A.loc[(p, m), "std"] if (p, m) in A.index else 0 for p in protos]
        x = np.arange(len(protos)) + (i - (len(methods) - 1) / 2) * w
        ax.bar(x, mu, w * 0.9, yerr=sd, color=C[i], label=nm, error_kw={"lw": 0.6, "ecolor": INK2})
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(np.arange(len(protos)), pn)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("AUROC")
    ax.legend(ncol=3, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    save(fig, "protocols")


def fig_scenarios():
    p = os.path.join(RES, "scores", "blocked_all__all__per_host.npz")
    z = np.load(p, allow_pickle=True)
    y, cfg, host = z["test_y"], z["test_config"], z["test_host"]
    g = np.array([c.split("/")[2] for c in cfg])
    ht = np.where(host == "GS_1", "GS", "CS")
    cells = [("CS", "Gaussian_Off"), ("CS", "Gaussian_On"), ("GS", "Gaussian_Off"), ("GS", "Gaussian_On")]
    cn = ["CS, off", "CS, on", "GS, off", "GS, on"]
    methods = [("LOF", "LOF"), ("SeqAE", "SeqAE (one-sided)"), ("AMTEAD-v2", "AMTEAD-v2"),
               ("XGBoost (sup.)", "XGBoost (sup.)")]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    w = 0.2
    for i, (m, nm) in enumerate(methods):
        s = z[f"{m}|0|test"]
        v = []
        for h, gg in cells:
            mk = (ht == h) & (g == gg)
            v.append(roc_auc_score(y[mk], s[mk]) if len(np.unique(y[mk])) == 2 else np.nan)
        ax.bar(np.arange(4) + (i - 1.5) * w, v, w * 0.9, color=C[[1, 0, 3, 5][i]], label=nm)
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(range(4), cn)
    ax.set_ylabel("AUROC (blocked, seed 0)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "scenarios")


def fig_sequential():
    S = json.load(open(os.path.join(RES, "sequential.json")))
    D, M = pd.DataFrame(S["detection"]), pd.DataFrame(S["mitigation"])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
    rules = ["single", "k_of_n", "cusum"]
    rn = ["Single window", "3-of-5", "CUSUM"]
    D = D[D.gaussian == "Gaussian_Off"]  # same scenario as the first rows of Table V
    for i, (r, nm) in enumerate(zip(rules, rn)):
        Dr = D[D.rule == r]
        x = np.sort(Dr[Dr.detected].delay_s.values)
        axs[0].step(np.r_[0, x], np.r_[0, np.arange(1, len(x) + 1) / len(Dr)], where="post", lw=2, color=C[i],
                    label=f"{nm} ({Dr.n_fa.sum() / Dr.normal_hours.sum():.0f} FA/h)")
    axs[0].set_xscale("symlog", linthresh=1)
    axs[0].set_xlabel("Detection delay (s)")
    axs[0].set_ylabel("Attacks detected (Gaussian off)")
    axs[0].set_ylim(0, 1)
    axs[0].legend(fontsize=6.5, loc="upper left")
    pols = ["none", "block", "tiered", "tiered_hyst", "id_bucket", "gated_bucket"]
    pn = ["None", "Block", "Tiered", "Tiered+hyst.", "ID bucket", "Gated bucket"]
    G = M.groupby(["policy", "gaussian"])[["normal_legit_served", "attack_legit_served"]].mean()
    x = np.arange(len(pols))
    w = 0.27
    series = [(("Gaussian_Off", "attack_legit_served"), "Under flood, quiet system"),
              (("Gaussian_On", "attack_legit_served"), "Under attack, busy system"),
              (("Gaussian_On", "normal_legit_served"), "Benign surge, no attack")]
    for j, ((g, col), nm) in enumerate(series):
        axs[1].bar(x + (j - 1) * w, [G.loc[(p, g), col] * 100 for p in pols], w * 0.9, color=C[j], label=nm)
    axs[1].set_xticks(x, pn, rotation=20)
    axs[1].set_ylabel("Legitimate requests served (%)")
    axs[1].set_ylim(0, 105)
    axs[1].legend(fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "sequential_mitigation")


if __name__ == "__main__":
    for f in (fig_drift, fig_protocols, fig_scenarios, fig_sequential):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, e)

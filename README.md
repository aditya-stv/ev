# AMTEAD-v2: hardware-counter DDoS detection for EV charging authentication, re-evaluated

This repository holds a leakage-free benchmark of label-free and semi-supervised detectors on the
hardware-performance-counter (HPC) traces of CICEV2023, a calibrated reference detector
(AMTEAD-v2), and a request-level replay of the real authentication logs for mitigation.

The paper is `latex/main.tex`, the original AMTEAD paper revised in place with the corrected method
and results (build it with the commands below). The audit that motivated the revision is `AUDIT.md`.

> **About the v1 numbers.** The first version reported 93.94 % accuracy. That figure came from one of
> 32 scenario folders, from random splits of windows that overlap by up to 80 %, and from scores
> min–max normalised over the test batch. With those fixed, the v1 model reaches an AUROC of 0.83 at
> 19.8 % FPR over all scenarios. The v1 code and models are kept unchanged in `legacy/`, and the
> v1 text of the paper is at git tag `v0-as-audited`, so they can be reproduced.

## Results

All results use sample-disjoint windows, 112 traces (4 duplicated, contradictorily labelled traces
removed) and 3 seeds. Fold protocols are averaged over folds first.

AUROC by protocol:

| Method | Blocked | LOATO (unseen attack type) | Gaussian hold-out | LOHO (new host) | Chrono. |
|---|---|---|---|---|---|
| Isolation Forest | 0.874 | **0.857** | 0.713 | **0.749** | **0.644** |
| LOF | **0.928** | 0.846 | **0.871** | 0.662 | 0.525 |
| v1 architecture (CAE + Deep SVDD) | 0.856 | 0.819 | 0.795 | 0.616 | 0.530 |
| **AMTEAD-v2** (LOF + two-sided SeqAE) | 0.910 | 0.837 | 0.833 | 0.661 | 0.566 |
| Deep SAD, 200 labelled windows | 0.978 | 0.952 | 0.884 | 0.736 | 0.776 |
| AMTEAD-v2-SAD, 200 labelled windows | 0.980 | 0.944 | 0.886 | 0.731 | 0.736 |
| XGBoost (supervised upper bound) | 0.999 | 0.992 | 0.919 | 0.793 | 0.975 |

Bold marks the best label-free AUROC among these rows. Table II of the paper has all 17 detectors.

**What the results show:**

- **No label-free detector dominates.** Deep one-class models do not beat classical ones, and the
  corrected v1 architecture is below the best classical detector on every protocol.
- **The operating point holds only in known regimes.** Per-host split-conformal thresholds target
  α = 1 %. AMTEAD-v2 reaches 0.64 % FPR in the blocked protocol (38 false alarms per hour per host,
  TPR 0.437). The FPR rises to:
  - 4.2 % on unseen attack types;
  - 12.9 % under benign traffic surges;
  - 9.4 % on new hosts.
- **The traces have two traps:**
  - an end-of-run load phase, where normal runs end at 1.5–2.5× the cycles of the rest of the run;
  - inverted anomalies on the saturated grid server, where one-sided reconstruction scores reach an
    AUROC of about 0.09.
- **Density scores are fragile.** With 5 % attack windows mixed into the training data, LOF drops
  from 0.928 to 0.442. Isolation Forest is unaffected.
- **Request timing is a stronger signal.** An Isolation Forest on 25 authentication inter-arrival
  times reaches 0.968 on unseen attack types.
- **Host-level alerts cannot protect sessions.** Attack requests reuse the same 53 charger IDs as
  legitimate ones. In the replay of the real logs, no detector-driven policy serves more than
  17.5 % of legitimate requests during a flood on a quiet system.

`results/SUMMARY.md` has every table in Markdown. The raw results are the JSON files in `results/`.

## Layout

| Path | Contents |
|---|---|
| `amtead/data/` | CICEV2023 loader (deduplication), windowing, the five split protocols |
| `amtead/features/v2.py` | 46 window features in 6 groups; `ContextScaler` (pooled / per host type / per host) |
| `amtead/models/` | Classical baselines, CAE (Hutchinson penalty), Deep SVDD, Deep SAD, SeqAE |
| `amtead/scoring.py` | Robust score fusion, split-conformal and EVT thresholds |
| `amtead/sequential.py` | k-of-n and CUSUM decision rules |
| `amtead/mitigation.py` | Request-level replay of the authentication logs through admission policies |
| `amtead/inference.py` | `Detector`: fit, score, streaming step, save and load (no pickles), latency benchmark |
| `amtead_production.py` | Command-line scorer (`score`, `replay`) on top of `Detector` |
| `scripts/` | Benchmark, ablations, sequential and mitigation study, tables, figures, training |
| `models_v2/` | Released AMTEAD-v2 detector (`config.json`, LOF reference set, SeqAE weights) |
| `results/` | Benchmark JSON, ablations, `sequential.json`, `SUMMARY.md` (per-window scores are git-ignored) |
| `latex/` | Paper source (revised in place), generated tables (`tables/`, including `numbers.tex`) and figures |
| `tests/` | Leakage, split, scoring and inference tests |
| `legacy/` | v1 code, models (`models_best/`) and figures, unchanged |
| `simulator/` | Live web console running the v2 detector on held-out windows (see below) |

`PROJECT_OVERVIEW.md`, `PROJECT_SUMMARY.md` and `VISUAL_GUIDE.md` describe the v1 system.

## Reproduce

```bash
pip install -r requirements.txt pytest
pytest -q                                   # data-leakage, split, scoring and inference tests

python scripts/run_benchmark.py --protocols blocked_all loato
python scripts/run_benchmark.py --protocols gaussian_holdout loho chrono_all --out results/part2
python scripts/run_sequential.py            # CUSUM / k-of-n and the log replay
for e in context groups contamination onboarding timediff hutchinson; do
  python scripts/run_ablation.py $e
done
python scripts/make_tables.py               # latex/tables/*.tex, numbers.tex, results/SUMMARY.md
python scripts/make_figures.py
python scripts/check_paper_numbers.py       # every \res{} number in the paper exists
cd latex && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The dataset is downloaded on first use through `kagglehub` (Kaggle mirror
`agungpambudi/secure-intrusion-detection-ddos-attacks-profiling`). The full benchmark takes a
few hours on a laptop CPU.

Paper numbers are never typed by hand. `make_tables.py` writes them to `latex/tables/numbers.tex`
as `\res{key}` macros, and `check_paper_numbers.py` fails if the paper uses a key that does not
exist.

## Use the detector

```bash
python scripts/train_detector.py --out models_v2      # retrain (writes a report.json)
python amtead_production.py score samples.csv          # columns host,cycles,instructions,branch
python amtead_production.py replay --trace 0          # stream one CICEV2023 trace with alarms
```

```python
from amtead.inference import Detector
det = Detector.load("models_v2")
z = det.score(W, hosts)            # W: (n, 25, 3) raw cycles/instructions/branch windows
d = det.step(W[0], "GS_1")         # streaming: score, threshold, CUSUM, tier, alarm
```

Scoring one window takes about 5 ms (p99 15 ms) on a laptop CPU, and 0.12 ms per window in batches.
Reloading reproduces the benchmark scores exactly.

## Live console

`simulator/` is a web console that runs the released AMTEAD-v2 detector live, window by window, on
the 5,823 held-out test windows of the blocked protocol. These windows share no samples with
training or calibration. For each window the console shows:

- the 46 features and their per-host scaled values;
- the LOF and two-sided SeqAE scores;
- the fused score against the host's conformal threshold;
- the CUSUM statistic and alarm;
- the admission tier, set by the share of the last 10 windows over the threshold (100/75/50/25/10 %
  of requests admitted).

Every live decision (score, tier, CUSUM) is checked against the offline evaluation. On these windows
the detector reaches AUROC 0.910, 0.63 % FPR and 38 false alarms per hour per host.

Hosted at https://adityastviitm-amtead.hf.space.

```bash
pip install -r requirements.txt -r simulator/requirements.txt
python simulator/build_v2_package.py        # once: writes simulator/data/cicev_v2_package.pkl
python simulator/server.py                  # http://localhost:8000
python simulator/make_deploy_bundle.py      # self-contained folder for Hugging Face Spaces / Docker
```

The v1 scripts are kept so the v1 numbers can be reproduced: `build_real_dataset.py`,
`amtead_core.py` and `make_paper_figures.py`, with the v1 package `data/cicev_test_package.pkl`.
With score bounds fixed on its validation split, the v1 model reaches 88.38 % accuracy, 78.62 % TPR
and 1.85 % FPR on its original single-folder split.

## Dataset

CICEV2023: Y. Kim, S. Hakak and A. Ghorbani, "DDoS Attack Dataset (CICEV2023) against EV
Authentication in Charging Infrastructure", PST 2023. Dataset page:
https://www.unb.ca/cic/datasets/cicev2023.html

## Authors

- Aditya Mohan Srivastava, Department of Cyber Security and Digital Forensics, National Forensic
  Sciences University, Tripura Campus
- Dr. Panem Charanarur, Department of Cyber Security and Digital Forensics, National Forensic Sciences
  University, Goa Campus

## Links

- Paper: `latex/main.tex` (compiled: `latex/main.pdf`)
- Live dashboard: https://adityastviitm-amtead.hf.space
- Dataset: https://www.unb.ca/cic/datasets/cicev2023.html (Kaggle mirror used here:
  https://www.kaggle.com/datasets/agungpambudi/secure-intrusion-detection-ddos-attacks-profiling)

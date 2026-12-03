# AMTEAD: Advanced Multi-Tier Ensemble for Anomaly Detection in EV Charging Infrastructure

Unsupervised DDoS detection for electric-vehicle charging authentication, with a
confidence-based 5-tier graduated mitigation policy. AMTEAD fuses a **Deep SVDD**
and a **Contractive Autoencoder** over 48 statistical features extracted from
hardware-performance-counter traces of the CICEV2023 dataset.

**Live console:** https://adityastviitm-amtead.hf.space

> **Status (Dec 2026): results under revision.** An audit found that the headline numbers below
> come from a single scenario, a random split of overlapping windows and test-batch score
> normalisation. A leakage-free re-evaluation is in progress on branch `rework-v2`; see
> `AUDIT.md`. Treat the table below as a legacy result.

## Results (CICEV2023 test split, n = 1,188)

| Metric | Value |
|---|---|
| Accuracy | 93.94% |
| Attack detection rate (TPR) | 91.25% |
| Normal traffic preserved (TNR) | 96.63% |
| Precision | 96.44% |
| F1-score | 93.77% |
| False positive rate | 3.37% |
| ROC-AUC | 0.991 |
| Confusion matrix (TN / FP / FN / TP) | 574 / 20 / 52 / 542 |
| End-to-end latency per window | ~10–40 ms (budget < 100 ms) |

Mitigation tiers (confidence `conf = 1 − 0.8^(s_ens/τ)`):

| Tier | Confidence | Action | Normal | Attack |
|---|---|---|---|---|
| ALLOW | < 0.20 | pass unchanged | 574 | 52 |
| MONITOR | 0.20–0.40 | log, allow | 19 | 278 |
| THROTTLE_25 | 0.40–0.60 | rate limit to 75% | 1 | 145 |
| THROTTLE_75 | 0.60–0.80 | rate limit to 25% | 0 | 69 |
| BLOCK | > 0.80 | drop | 0 | 50 |

## Pipeline

```
HPC window (25 samples × [cycles, instructions, branches])
  → 48 features (7 categories, last 20 samples)
  → StandardScaler
  → Deep SVDD  (48→64→32→16)  ‖φ(x) − c‖²   ─┐
  → Contractive AE (48→128→64→16→…→48) ‖x − x̂‖² ─┴→ s_ens = 0.2·s̃_SVDD + 0.8·s̃_CAE
  → threshold τ = 0.004248 → confidence → 5-tier mitigation
```

Training uses only normal traffic (970 sequences); the validation split tunes the
fusion weights and threshold.

## Repository layout

| Path | Contents |
|---|---|
| `main_final_ensemble.py` | Training + evaluation (downloads CICEV2023 via kagglehub) |
| `advanced_features.py`, `deep_svdd_advanced.py`, `contractive_ae.py` | Feature extractor and models |
| `amtead_production.py`, `test_production.py` | Production inference wrapper |
| `models_best/` | Trained ensemble used by the paper and simulator |
| `simulator/` | Real-time web console (FastAPI + WebSocket) running the trained model live |
| `latex/` | IEEE paper source, figures and compiled `main.pdf` |
| `new_visualization/` | Result figures |
| `PROJECT_OVERVIEW.md`, `PROJECT_SUMMARY.md`, `VISUAL_GUIDE.md` | Extended documentation |

## Run the simulator locally

```bash
pip install -r requirements.txt -r simulator/requirements.txt
cd simulator
python server.py            # open http://localhost:8000
```

On Windows you can double-click `simulator/run_simulator.bat`.

The console streams authentic CICEV2023 test windows through the full pipeline,
enforces the mitigation tiers, and shows the session confusion matrix next to the
full-test-set benchmark. **Evaluate full split** reproduces the table above.

Useful scripts in `simulator/`:

- `build_real_dataset.py` — rebuilds `data/cicev_test_package.pkl` from the raw dataset (exact paper split)
- `make_paper_figures.py` — regenerates the ROC and mitigation figures in `latex/figures/`
- `make_deploy_bundle.py` — assembles a self-contained bundle for Hugging Face Spaces / Docker

## Retrain

```bash
python main_final_ensemble.py   # writes models/ ; copy to models_best/ to use it in the simulator
```

## Dataset

CICEV2023 — Canadian Institute for Cybersecurity, EV charging authentication DDoS
profiling dataset (Kaggle mirror: `agungpambudi/secure-intrusion-detection-ddos-attacks-profiling`).

## Authors

Aditya Mohan Srivastava (NFSU Tripura) · Rahul Kumar Dubey (Bosch)

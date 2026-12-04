# AMTEAD — Audit Report and Implementation Plan

**Audit date:** 4 December 2026
**Audited:** GitHub `aditya-stv/ev` at commit `316ef61` (byte-identical to local `code/` + `simulator/` for all model code, the trained model and `latex/main.tex`), the 8-page IEEE manuscript, the trained model in `models_best/`, the simulator, and the related local folders (`bosch code v3 perfinal ready/`, `code - v2/`, `cma replication/`, reference PDFs).
**How:** line-by-line code and manuscript review, exact reproduction of the paper's numbers from the saved model, and new controlled experiments on the CICEV2023 copy cached on this machine. Nothing in your repo or folders was modified. Scripts and logs are in `audit/` (in the project folder) so every number below can be re-run.

---

## 1. Verdict

The repository reproduces the paper's headline table exactly (TN 574 / FP 20 / FN 52 / TP 542). The problem is what that table measures. The 93.94 % figure comes from one of sixteen scenario configurations, with overlapping windows shared between train and test, rescaled using the test set's own minimum and maximum, from a single unseeded run. When I removed these problems one at a time (§3):

- **Retraining** the same code on the same split gives 85.0 ± 9.0 % accuracy over 8 seeds. The best seed reaches 92.2 %, so the released model is a favourable draw.
- **Splitting chronologically** instead of at random, on the same data, drops AUC from 0.99 to 0.72 ± 0.10. False-positive rate rises to 24 ± 17 %.
- **Scoring all scenarios** with the published model and deployable (frozen) constants gives 19.8 % FPR. Against the dataset's "smart" Gaussian attacker the AUC is 0.55, close to chance.
- **Training on normal data from every scenario** and testing on later data, AMTEAD scores AUC 0.41 ± 0.09. Six standard unsupervised baselines score 0.40–0.59. A supervised random forest on the same 48 features reaches 0.98.

The last result is the central one. The features do contain the attack signal, but an attack window is not an outlier relative to normal behaviour pooled across hosts and scenarios. Normal behaviour varies more between contexts than attacks shift it within one. Every pooled one-class detector I tried failed. Seven methods from three families failing together points to the representation and the definition of "normal", not the network. Detection most likely has to be relative to each host's own normal behaviour (§5, §7).

Separately, the manuscript describes a system that differs from the code (features, "contractive" loss, feature-importance method, dataset nature, software environment). It compares against three papers using numbers that are not in those papers, and cites references with wrong authors, titles, pages and DOIs.

**The paper should not be submitted in its present form.** The idea underneath it is sound and under-explored: lightweight, host-side detection of authentication DDoS from hardware performance counters, with a graduated response. Sections 5–7 set out how to turn it into a paper that survives review. The most likely publishable form is a rigorous benchmark showing why the naive approach fails, plus a context-aware detector that works.

### Claim versus evidence

| # | The paper says | What the evidence shows |
|---|---|---|
| 1 | 93.94 % accuracy, 91.25 % TPR, 3.37 % FPR | Reproduces only when scores are min–max rescaled over the **test batch**. With constants frozen from validation (the only deployable option) the same model gives **88.38 % / 78.62 % / 1.85 %**. On random halves of the test set the paper's protocol ranges from 56.9 % to 96.5 %. Retraining with the same code: **85.0 ± 9.0 %** (8 seeds; best 92.2 %). |
| 2 | "Assessed on the CICEV2023 dataset" | Uses the first 2,500 samples of 8 traces from **1 of 16** scenario configurations: 11.4 % of the samples, 3,960 of ~35,000 windows. Your own full-data run (`full_dataset_results/`) records **48.2 % accuracy, 4.6 % attack recall**. With frozen constants: **78.6 % accuracy at 19.8 % FPR**, and **AUC 0.55** on the Gaussian "smart attacker" scenarios. |
| 3 | "Unbiased evaluation" on a held-out test set | **99.9 %** of test windows share raw samples with a training window; 73.9 % are ≥80 % identical to one. A chronological split without overlap drops AUC to **0.72 ± 0.10** and accuracy to **67.7 ± 9.4 %**. |
| 4 | "Unsupervised … without needing attack labels", "zero-day" | Labels are used four ways (§2 A4). Fusion weights and threshold are tuned on labelled attacks of the same kind as the test attacks. Zero-day detection is never tested. |
| 5 | Ensemble 93.94 % beats Deep SVDD 89.2 % and CAE 87.8 % | No code produces 89.2 or 87.8. On the paper's test set the best accuracy Deep SVDD can reach at any threshold is **83.3 %**; the CAE alone can reach **94.8 %**, above the reported ensemble. Over 8 retrains the autoencoder alone (AUC 0.982 ± 0.002) **beats** the ensemble (0.944 ± 0.030). |
| 6 | Contractive Autoencoder + Deep SVDD | The autoencoder has no contractive (Jacobian) term. Deep SVDD's loss falls 8,000× to 0.00026: the hypersphere-collapse signature. |
| 7 | 48 features in 7 categories (min, max, median, 8 AR coefficients, 10 FFT features, "packet sizes and inter-arrival times") | The code computes a different 48 (§2 B2). There are no packets in this dataset. |
| 8 | "5-tier mitigation … in less than 100 ms", "production-ready" | Tiers are labels attached to scores; nothing is throttled and no effect is measured. 46.8 % of attack windows get MONITOR (i.e. allowed). `amtead_production.py` returns score 0.0 for **every** single window and never raises an alarm. |
| 9 | Outperforms three IEEE TSG papers | Those papers address different attacks on different data; several numbers attributed to them are not in them. No baseline is run on the same data. On the paper's own features and split, LOF (0.983), Mahalanobis distance (0.980) and PCA reconstruction (0.975) beat the retrained ensemble (0.944 ± 0.030) and come close to the released one (0.991). |
| 10 | "Real DDoS attacks", "network traffic" | CICEV2023 is generated by a simulator and the inputs are hardware-performance-counter traces, per the dataset's own documentation. |
| 11 | Reference list | The three central references carry wrong authors, titles, pages and DOIs; one reference cannot be found at all (Appendix A). |

---

## 2. Findings

Severity: **Critical** = invalidates a headline claim or would cause desk rejection / post-publication trouble. **Major** = weakens the paper substantially. **Minor** = presentation.

### A. Evaluation validity (Critical)

**A1. Only one scenario, and only its first 2,500 samples, is evaluated.**
[main_final_ensemble.py:65](code/main_final_ensemble.py:65) groups by `(sid, label)` across all 32 `STAT.json` files, concatenates them in file order, and [line 73](code/main_final_ensemble.py:73) truncates to 2,500 samples. The dataset has only four hosts (three charging stations and `GS_1`), so this yields exactly 8 traces × 495 windows = 3,960. I traced the provenance: 3,953 of those windows come from `Correct_ID / Random_CS_Off / Gaussian_Off`, and 7 spill into the next file (5 windows straddle two unrelated recordings). The other three attack types (Wrong_ID, Wrong_EV_TS, Wrong_CS_TS), the randomised-station mode and the Gaussian "smart attacker" mode — which the dataset authors describe as imitating normal authentication timing — are never seen.
The file list at [line 36](code/main_final_ensemble.py:36) is also unsorted, so which scenario lands in "the first 2,500" depends on the filesystem.
Your own full-dataset run already shows the consequence: `bosch code v3 perfinal ready/full_dataset_results/test_metrics.json` records accuracy 0.482, attack recall 4.58 %, ROC-AUC 0.781 on 35,111 windows. That result is not mentioned in the paper.
I re-scored all 116 traces with the published model, windowing each trace separately and freezing normalisation constants from the paper's validation split (§3, Part 3). Result: AUC 0.826, accuracy 78.6 %, TPR 77.1 %, **FPR 19.8 %**. Three slices matter:
- **Gaussian "smart attacker":** AUC 0.551, FPR 40.2 %.
- **Grid server:** recall 45.9 %.
- **The paper's own scenario, full traces:** charging-station FPR rises to 15.8 % once windows beyond sample 2,500 are included. Validated FPR on the first 2,500 samples was 1.85 %. The model has fitted the early part of each recording, not normal behaviour.

**A2. Train/test leakage from overlapping windows.**
Windows are 25 samples with stride 5 ([line 75](code/main_final_ensemble.py:75)), so neighbours share 80 % of their samples. [Lines 104–110](code/main_final_ensemble.py:104) then split them at random. Measured: 1,187 of 1,188 test windows share raw samples with at least one training window, and 878 have a training neighbour one stride away. For a one-class model this mainly inflates the true-negative rate: the "unseen" normal test windows are near-copies of what the model memorised. The effective sample size is also far below 1,188 — the windows come from 8 traces.
I tested a chronological split on the same 3,960 windows: first 60 % of each trace for training, next 20 % for validation, last 20 % for test, no shared samples. Over 8 seeds: ensemble AUC **0.72 ± 0.10** (range 0.58–0.89), accuracy 67.7 ± 9.4 %, FPR 24.4 ± 16.9 %. This captures both the leakage and the drift within each recording. A deployed detector faces both.

**A3. Scores are normalised with test-set statistics.**
[Lines 228–229](code/main_final_ensemble.py:228) min–max scale the SVDD and CAE scores over the test batch, then apply the threshold chosen on validation-scaled scores. The two scales differ: the largest CAE error is 108 on validation and 57.9 on test, so test scores are effectively multiplied by ~1.9 relative to the scale the threshold was chosen on. The validated operating point was 88.3 % accuracy / 78.4 % TPR / 1.7 % FPR; the reported 93.9 % / 91.3 % / 3.4 % is a different operating point reached by accident of one outlier. Three further consequences:
- The threshold τ = 0.004248 sits at 0.4 % of the normalised range. One extreme sample defines the scale.
- A single window cannot be scored at all (min = max), which is exactly why the production class fails (C1).
- The simulator hard-codes the test batch's min/max as its "bounds" ([engine.py:66](simulator/engine.py:66), [build_real_dataset.py:115](simulator/build_real_dataset.py:115)), so the live demo reproduces Table III by construction.

**A4. The method is not unsupervised as evaluated.** Labels enter in four places:
1. selecting the normal-only training rows ([line 117](code/main_final_ensemble.py:117)) — legitimate for one-class learning, but it is label use;
2. the `StandardScaler` is fitted on all 1,940 training rows, half of them attacks ([line 113](code/main_final_ensemble.py:113); `scaler.n_samples_seen_ == 1940`), contradicting "only the 970 normal sequences … are used to fit the models";
3. the feature extractor's KL baseline is fitted on **all** 1,980 normal windows including validation and test normals ([lines 89–91](code/main_final_ensemble.py:89));
4. fusion weights and threshold are grid-searched on a labelled, 50 %-attack validation set ([lines 155–200](code/main_final_ensemble.py:155)).
Point 4 is decisive: a method whose decision threshold is fitted on labelled attacks from the test distribution is semi-supervised. The accurate description is *one-class training with supervised calibration*. "Zero-day" would require attacks at test time that were absent at calibration time; no such experiment exists.

**A5. One unseeded run; signs of tuning against the test split.**
No `torch.manual_seed` is set anywhere, so the paper's model cannot be regenerated. The training script prints test metrics next to hard-coded target bands and a hard-coded history of earlier results ([lines 263–274](code/main_final_ensemble.py:263): "Baseline 9.58 % attack recall … Deep SVDD only 42.42 %"), and the released model lives in `models_best/`. Together these indicate the design was iterated while watching test numbers. There are no confidence intervals, repeated seeds or cross-validation. I retrained the exact recipe 8 times on the paper's split. Accuracy under the paper's own protocol: **85.0 ± 9.0 %** (min 62.0 %, max 92.2 %). Ensemble AUC: 0.944 ± 0.030. The released 93.94 % / 0.991 lies above every rerun.

**A6. The threshold search cannot reach the right operating point.**
The grid only tries the 60th–88th percentile of validation scores ([line 162](code/main_final_ensemble.py:162)). With 50 % attacks in validation this can never flag more than 40 % of windows, capping validation recall near 80 %. Choosing a percentile of a mixed set also presumes knowledge of the attack prevalence. The objective at [lines 183–186](code/main_final_ensemble.py:183) counts normal recall twice (`normal_recall` and `100 − fp_rate` are the same quantity).

**A7. A balanced test set hides the base-rate problem.**
The 50/50 split makes precision look like 96 %. At the reported operating point, if 1 % of windows are attacks, precision is 21 %; at 0.1 % it is 2.6 %. The scenario's recorded sampling rate is about 9.7 samples/s, so with stride 5 each host produces roughly two decisions per second: a 3.37 % per-window FPR is about **one false alarm every 15 seconds per host** (≈240 per hour). The paper should report TPR at fixed low FPR and false alarms per hour. From the paper's own scores: TPR is 80.6 % at 1 % FPR and 38.9 % at 0.1 % FPR.

**A8. Dataset integrity issues not handled.**
At least two traces appear under both labels in the Kaggle mirror: `Correct_ID/Random_CS_Off/Gaussian_Off` GS_1 *normal* is identical to `…/Gaussian_On` GS_1 *attack* (2,464 samples), and `Wrong_EV_TS/Random_CS_On/Gaussian_On` GS_1 normal equals its attack trace. The first of these is the GS_1 normal trace the paper trains on. This needs checking against the original CIC distribution and cleaning before any full-dataset result is trusted. It may also explain why GS_1 is the weak host (A9).

**A9. One pooled model across unlike hosts.** On the paper's own test split, the three charging stations have FPR 0–1.3 % and TPR 94–96 %; the grid server has **FPR 10.7 % and TPR 81 %**. 17 of the 20 false positives are GS_1. Under the chronological split the grid server's AUC is **0.08**: its late normal windows look more anomalous than its attack windows. The charging stations stay at 0.86–0.95. Across all scenarios (Part 4) the split is the same: charging stations 0.58, grid server 0.17. The grid server needs its own model or its own reference distribution.

### B. The manuscript does not describe the code (Critical)

**B1. The Contractive Autoencoder is not contractive.** Equation (2) has a Jacobian Frobenius-norm penalty. The training loop uses `torch.mean(z ** 2)` — an L2 penalty on the latent code with weight 1e-4 ([contractive_ae.py:138–143](code/contractive_ae.py:138), commented "Simplified"). The `_contractive_loss` method ([lines 86–98](code/contractive_ae.py:86)) is never called and would not compute a Frobenius norm if it were. As implemented this is a plain dropout autoencoder.

**B2. The feature list in §III-C is not what is computed.**

| Paper | Code ([advanced_features.py](code/advanced_features.py)) |
|---|---|
| "16 per counter stream" | 15 per stream + 3 cross-stream correlations |
| Basic statistics: mean, std, min, max, median, variance | mean and std only |
| Kurtosis, skewness, CV | present |
| Entropy + KL divergence | present (5-bin entropy; KL against a stored baseline) |
| IQR | present |
| 10 FFT features | 12 (dominant frequency, total energy, low band, high band × 3) |
| 8 AR coefficients | 3 lag-1 autocorrelations |
| 1 rate-of-change feature | 6 (mean and std of first difference × 3) |
| "packet sizes and inter-arrival times", "packet rates" | no packet data exists; inputs are cycles, instructions, branches |

The paper's seven category counts (6+3+2+1+10+8+1) sum to 31, not 48.

**B3. Deep SVDD is built in the way its authors warn against.** Every layer has a bias and there is affine BatchNorm ([deep_svdd_advanced.py:23–35](code/deep_svdd_advanced.py:23)); with those, mapping every input to the centre is a trivial optimum. The saved training curve shows it: loss 2.09 → 0.00026 over 100 epochs, and the largest training-normal distance is 0.00023. What remains gives AUC 0.907 — the weak member of the pair. There is no autoencoder pre-training. The paper itself notes that Deep SVDD "can suffer from hypersphere collapse" and then does nothing to prevent it.

**B4. The ensemble claim is not supported.** See row 5 of the table. For the released model, fusion adds 0.005 AUC over the CAE alone. Over 8 retrains, fusion **costs** 0.04 AUC on average (0.944 ± 0.030 vs 0.982 ± 0.002) and makes results 15× more seed-dependent, because the collapsed SVDD injects noise. In all 8 retrains the grid search chose w_SVDD = 0.2, the lowest weight it was allowed. The numbers 89.2 % and 87.8 % occur only in the `.tex` file.

**B5. "Permutation importance on the ensemble detector" is something else.** The figure script computes Cohen's d between the normal and attack classes per feature (the label on the plot axis is "Importance (Cohen's d)"). That uses attack labels and says nothing about what the ensemble relies on. The conclusion drawn from it ("validating our hypothesis that temporal and spectral patterns differentiate attacks") does not follow.

**B6. The dataset is mis-described.** The manuscript calls CICEV2023 "real DDoS attacks", "network traffic from multiple charging stations", "raw network packets", and contrasts it with others' "simulated data" (Table VI, §V-I). The CIC page states the dataset was generated with a simulator of EVs, charging stations and a grid server; the creator's later thesis adds that it uses a simplified hash-and-XOR authentication rather than ISO 15118/OCPP. Section IV-A says both "real" and "simulated" within two sentences. The paper also says "three counter-overhead streams", but going by the dataset's data dictionary `STAT.json` appears to hold the per-target totals; the per-symbol overhead data is in `TOP.json`, which is unused.

**B7. The stated environment cannot have produced the model.** §IV-B says Python 3.8, PyTorch 1.12, scikit-learn 1.1, Tesla V100. The repo's `requirements.txt` pins scikit-learn 1.7.2 "to match the saved scaler" and torch ≥ 2.2; the bytecode is CPython 3.12; PyTorch 1.12 does not run on Python 3.12. State the real environment.

**B8. The state-of-the-art comparison is not valid.** (Checked against the three PDFs in this folder.)
- Jahangir et al. is described as "semi-supervised … requires attack labels". Its abstract says *unsupervised*, trained on attack-free data.
- "70–95 % depending on attack duration" and "30 % false negatives for fast attacks" are attributed to Jahangir. Neither figure appears in its text (I searched the extracted text; numbers drawn only inside figures would not show up). The 92 % accuracy / 30 % false-negative figures are Kabir's BPNN results for 20-second attacks. Table VI has identical "70–94 %" and "6–30 %" cells under both papers.
- "92 % attack prediction accuracy" for Girdhar: the number 92 does not occur in that paper's text.
- "200–350× faster than [Kabir]" compares a neural-network forward pass with the settling time of a wide-area H∞ power-system controller. These are not the same kind of quantity.
- All three address different attacks (charge manipulation, switching, STRIDE scenarios) on different data. None is a baseline for authentication DDoS on HPC traces. "48 features vs 3–10" is not a performance advantage.

**B9. Bibliography errors.** See Appendix A. Wrong author first names, titles, page ranges and DOIs for the three papers the comparison rests on; one reference that cannot be located; 17 entries of which only 9 are cited.

### C. System and mitigation claims (Critical / Major)

**C1. The "production" class cannot detect anything.** `AMTEADProduction.predict` scores one window by min–max scaling a batch of one ([amtead_production.py:161–162](code/amtead_production.py:161)), which is always 0. I ran the file's own demo: its "anomaly sample" is classified Normal with score 0.0000, and 0 of 200 ten-times-amplified windows are flagged. Additional defects: the threshold is the 60th percentile of *training-normal* scores ([line 148](code/amtead_production.py:148)), which would flag 40 % of normal traffic if scoring worked; weights are 0.30/0.70 rather than the paper's 0.2/0.8; confidence and tier rules differ from the paper's formula; `test_production.py` loads `models/amtead_final.pkl`, which is not in the repo, and tests on synthetic Gaussians. The repo therefore contains three inconsistent definitions of confidence and tiers.

**C2. Mitigation is asserted, not evaluated.** No traffic is rate-limited anywhere. The only "mitigation result" is the histogram of tier labels. By that histogram, 8.4 % of attack windows are blocked and 44.4 % throttled-or-blocked; MONITOR (46.8 %) lets traffic through, so "91.2 % receive an active response" overstates it. There is also a design gap: counters measured on the authentication process say *that* the host is under load, not *which* requests are malicious, so "throttle to 75 %" throttles legitimate users equally. And decisions are made per window with no smoothing, so tiers will flap.

**C3. The confidence formula is not a confidence.** `1 − 0.8^(s/τ)` is constructed so the threshold lands on 0.20. It is monotone in the score but uncalibrated; the tier edges are arbitrary.

**C4. Latency claim.** The repo measures 39 ms mean / 73 ms p99 per window on a laptop CPU, so "<100 ms inference" holds. But a decision needs a full window: 25 samples at ~9.7 samples/s is about 2.6 s of signal before the first verdict. "Responds in under 100 ms" should be "inference takes under 100 ms; detection delay is dominated by the window length".

### D. Modelling and feature issues (Major)

- **D1. Heavy-tailed features, standard scaling.** 17 of 48 standardised features exceed |z| = 10 on training data (max 39.9). FFT energy scales with the square of the signal. Squared reconstruction error is then dominated by a handful of features and samples, which is why the score range is so skewed (A3).
- **D2. FFT features include the DC term**, so "spectral energy" is mostly the squared mean. Eight feature pairs correlate above 0.99. (The paper's statement that most pairs have |r| < 0.3 is true — 83 % — but the redundant ones are the high-leverage ones.)
- **D3. KL feature is ill-conditioned.** It computes KL(baseline ‖ window) on 20 bins with 20 window samples ([advanced_features.py:158–190](code/advanced_features.py:158)); empty window bins contribute `log(p/1e-10)`. It behaves as a noisy "is the window outside the baseline range" flag. The extractor also stores 39,600 raw baseline rows inside the pickle and rebuilds three histograms over them on every call.
- **D4. Only the last 20 of each 25-sample window are used** ([advanced_features.py:74](code/advanced_features.py:74)); the paper says so, but then the "25-sample window" is a 20-sample window.
- **D5. Stream alignment is assumed.** The three counters are joined by index. Lengths agree in all 116 traces, which is reassuring. Whether sample *k* is the same instant in all three is not documented; confirm it from the raw `perf` records. Sampling rates vary 20-fold across traces (4.3–84.3 samples/s, median 8.8). A 25-sample window therefore spans anywhere from 0.3 s to 5.8 s depending on the scenario. Normalise windows by time, not by sample count.
- **D6. Unused signal.** The dataset ships `time_diff.json` (time between consecutive authentication events — the feature its authors highlight for detection) and `TOP.json` (per-kernel-symbol overhead, ~78 symbols × 3 counters). Neither is used.
- **D7. Dropout + BatchNorm on 970 training rows** for networks of roughly 6k (SVDD) and 32k (autoencoder) parameters, with no early stopping or validation-loss monitoring.

### E. Engineering and reproducibility (Major / Minor)

- Whole Python objects are pickled (`amtead_ensemble.pkl`), tying the model to exact library versions and executing code on load. Save `state_dict` + a JSON config; export ONNX for deployment.
- `models/` and `models_best/` are byte-identical duplicates; the figures exist in three copies.
- No tests, no CI, no configuration file, no seed, no licence file. Hyper-parameters are literals spread over three scripts.
- Four divergent copies of the code on disk (`code/`, `bosch code v3 perfinal ready/`, `code - v2/`, `amtead-webapp/`); only `code/` + `simulator/` match GitHub. `code/requirements.txt` locally still lists TensorFlow.
- Docs reference things that do not exist (`AMTEADDetector` in `PROJECT_OVERVIEW.md`; `generate_all_charts_from_saved_model.py` in the training script; the figure-generation script survives only as a `.pyc`).
- The public Hugging Face demo presents test-derived constants as live inference (A3).

### F. Writing and presentation (Minor, but reviewers will notice)

- Fig. 1 is captioned and labelled as the architecture but is a results dashboard. There is no architecture diagram.
- 12 figures and 6 tables in ~4,000 words; several figures repeat the same confusion matrix or tier counts. t-SNE "explaining the 6–9 % error rates" is not something t-SNE can do.
- Unverifiable firsts: "the initial production-ready unsupervised framework", "first unsupervised ensemble".
- Register slips ("we want to be upfront", "that's 200 to 350 times faster", "you see in legitimate traffic"), missing punctuation ("zero-day attacks completely novel", "AMTEAD a unsupervised"), paraphrase artefacts ("give rise to significant risks", "initial" for "first").
- "We thank the reviewers for their valuable feedback" in an unsubmitted manuscript; ORCID fields are blank rules; the second author's e-mail domain looks misspelled.
- "1,188 test samples provide solid statistical grounding" (see A2).

---

## 3. Controlled re-evaluation

All runs: this laptop's CPU, the repository's own `DeepSVDD`, `ContractiveAE` and `AdvancedFeatureExtractor` classes unchanged, the paper's hyper-parameters (100 epochs, batch 64, latent 16), and the paper's own weight/threshold grid search. Baselines are scikit-learn defaults run on **identical feature matrices and splits**. Full log: [`audit/exp2_out.txt`](audit/exp2_out.txt). Total run time was about 85 minutes.

### Part 0 — Reproduction of the released model ([`audit/exp1_out.txt`](audit/exp1_out.txt))

| Released model, paper's split | Acc | TPR | FPR | AUC |
|---|---|---|---|---|
| Paper protocol (test-batch min–max) | 93.94 % | 91.25 % | 3.37 % | 0.991 |
| Frozen validation constants | 88.38 % | 78.62 % | 1.85 % | 0.991 |
| Best possible single threshold, CAE alone (oracle) | 94.78 % | — | — | 0.986 |
| Best possible single threshold, SVDD alone (oracle) | 83.25 % | — | — | 0.907 |

### Part 1 — Retraining the same recipe on the same split, 8 seeds

| | Mean ± std | Range |
|---|---|---|
| Ensemble AUC | 0.944 ± 0.030 | 0.879 – 0.981 |
| SVDD-only AUC | 0.824 ± 0.052 | 0.741 – 0.923 |
| **CAE-only AUC** | **0.982 ± 0.002** | 0.979 – 0.986 |
| Accuracy, paper protocol | 85.0 ± 9.0 % | 62.0 – 92.2 % |
| Accuracy, frozen constants | 82.5 ± 4.2 % | 73.3 – 86.8 % |
| TPR / FPR, frozen | 70.0 ± 7.3 % / 4.9 ± 1.7 % | |

Baselines, same features and split (AUC): **LOF 0.983**, Mahalanobis (Ledoit–Wolf) 0.980, PCA reconstruction 0.975, OC-SVM 0.956, Isolation Forest 0.918; supervised Random Forest 1.000.

### Part 2 — Same 3,960 windows, chronological split, no shared samples, 8 seeds

Scaler and KL baseline fitted on training normals only. Train / val / test = first 60 % / next 20 % / last 20 % of each trace.

| | Mean ± std | Range |
|---|---|---|
| Ensemble AUC | 0.724 ± 0.098 | 0.580 – 0.893 |
| SVDD-only AUC | 0.711 ± 0.108 | 0.556 – 0.895 |
| CAE-only AUC | 0.704 ± 0.019 | 0.665 – 0.729 |
| Accuracy (frozen) | 67.7 ± 9.4 % | 53.4 – 82.2 % |
| TPR / FPR | 59.9 ± 18.1 % / 24.4 ± 16.9 % | |

Baselines (AUC): **sum of squared z-scores 0.853**, OC-SVM 0.832, Isolation Forest 0.819, LOF 0.708, Mahalanobis 0.544, PCA 0.461; supervised Random Forest 0.9998.
Per-host autoencoder AUC (seed 0): charging stations 0.92 / 0.86 / 0.95, **grid server 0.08**.

### Part 3 — Released model on every scenario (frozen constants, per-trace windows)

| Slice | Windows | AUC | Acc | TPR | FPR |
|---|---|---|---|---|---|
| **All 116 traces** | 34,611 | 0.826 | 78.6 % | 77.1 % | 19.8 % |
| Gaussian off | 30,184 | 0.866 | 81.6 % | 79.5 % | 16.2 % |
| **Gaussian on ("smart" attacker)** | 4,427 | **0.551** | 58.5 % | 56.6 % | **40.2 %** |
| Charging stations | 26,063 | 0.838 | 83.2 % | 89.0 % | 22.4 % |
| Grid server | 8,548 | 0.810 | 64.8 % | **45.9 %** | 10.4 % |
| Paper's scenario, CS, full length | 4,402 | 0.874 | 86.3 % | 88.2 % | 15.8 % |
| Worst configuration (Correct_ID / Random_CS_Off / Gaussian_On / GS) | 568 | **0.231** | 13.7 % | 3.5 % | 23.8 % |

This slice includes the windows the model was trained on, which flatters it. The four attack types land close together (AUC 0.81–0.84). The attacker mode and the host type dominate.

### Part 4 — A realistic benchmark: normal training data from all scenarios, test on later data

Train = first 60 % of every normal trace across all 16 configurations (10,147 windows). Validation and test = the next 20 % and the last 20 % of every trace (6,469 and 6,456 windows, 50.7 % attacks). Features and scaler are re-fitted on training normals only.

| Method | Test AUC |
|---|---|
| AMTEAD ensemble (3 seeds) | 0.412 ± 0.091 |
| AMTEAD SVDD only | 0.427 ± 0.136 |
| AMTEAD CAE only | 0.477 ± 0.014 |
| Isolation Forest | **0.587** |
| Sum of squared z-scores | 0.496 |
| LOF | 0.473 |
| OC-SVM | 0.430 |
| PCA reconstruction | 0.428 |
| Mahalanobis | 0.402 |
| *Supervised Random Forest (upper bound, sees attack labels)* | ***0.978*** |

AMTEAD accuracy with frozen constants: 49.5 ± 14.8 %. Autoencoder AUC by slice: charging stations 0.58, grid server 0.17, Gaussian-on 0.32.

**Reading.** Every one-class method sits at or below chance, while a supervised model on the same features is near-perfect. The 48 features separate normal from attack *within* a context. They do not make attacks look unusual against the pooled spread of normal behaviour across hosts, configurations and time. AUC below 0.5 means late-recording normal windows look stranger than attack windows, i.e. the normal recordings drift. This is a property of the feature representation and of the evaluation, not of the network architecture. Tuning the autoencoder will not fix it. The fixes that can are per-host reference models, features defined relative to a host's own normal profile, scale-free ratios, the authentication time-delta signal, and decisions over time (§5).

### Caveats on these experiments

- Parts 1–2 use 8 seeds and Part 4 uses 3. Baselines are single runs with default settings, so better-tuned baselines would only strengthen the comparison.
- Part 4 still contains the two label-conflicting duplicate traces (A8). This mostly affects the grid-server slice. Cleaning them is Phase 1 of the plan.
- In Part 1 the scaler and KL baseline are fitted exactly as in the paper (including attack and test rows), to isolate the effect of seeds.
- "Chronological" here means splitting each recording by sample index. Normal and attack are separate recordings in CICEV2023, so this is not an attack-onset experiment. That needs spliced sequences (Phase 2).

---

## 4. What is worth keeping

- **The problem and the signal.** Host-side counters for authentication DDoS at a charging station is a practical angle: no packet inspection, no payload access, cheap to collect. Little work uses the HPC part of the CIC EV datasets.
- **The one-class framing.** Training on normal behaviour is the right default for infrastructure where attack data is scarce.
- **The signal is in the data.** A supervised model on your 48 features reaches AUC 0.98 across all scenarios with a chronological split, and the autoencoder alone reaches 0.98 within one scenario. The pipeline from counters to features is worth keeping. What needs to change is how "normal" is defined and how decisions are calibrated.
- **Graduated response** is a good systems idea. It needs an evaluation, not removal.
- **Small footprint.** Two MLPs of a few tens of thousands of parameters, ~40 ms on a laptop CPU, most of it in feature code that can be made 10× faster.
- **The simulator** is a strong demonstration asset once it runs on frozen constants.
- **Exact reproducibility of the reported table from the released artefacts** — this is what made the audit possible, and it is better than most repositories manage.
- **Your adjacent work**: the flash-crowd/DDoS three-class model, the earlier GMM + Isolation Forest variant with flash-crowd preservation, and the CMA replication with a market-cost impact model and VAE-based restoration. These are assets for §6.

---

## 5. How to improve what exists

Ordered by how much each changes the credibility of the paper. Item 3 is the technical fix that Part 4 of §3 points to; most of the rest is about measuring honestly whether it works.

1. **Fix the protocol first; touch the model second.** Load every scenario as its own trace, never concatenate across files, never truncate, deduplicate label-conflicting traces. Split by time with a gap of at least one window, or by trace. Report on four protocols: in-scenario chronological split; leave-one-scenario-out; leave-one-attack-type-out (the real zero-day test); leave-one-host-out.
2. **Freeze everything learned.** Scaler, KL/reference statistics, score normalisation and threshold must come from training/calibration normal data only and be stored with the model. One inference function shared by evaluation, the production class and the simulator.
3. **Define "normal" per context, not globally.** Pooled one-class detection fails on this dataset (§3, Part 4), so make detection relative. Options, cheapest first:
   - **Per-host reference statistics.** Standardise every feature by that host's own normal median and IQR before any model. Charging stations and the grid server have different load profiles; this alone removes the largest source of spread.
   - **Per-host or per-host-type models.** One small model for charging stations, one for the grid server. Compare with the pooled model in every table.
   - **Self-relative features.** Express the current window as deviation from the same host's recent normal profile (z-score, ratio, Wasserstein distance), so a model learns "change", not "level".
   - **Scale-free counter ratios.** Instructions per cycle and branches per instruction are much less sensitive to overall load than raw counts.
   - **Condition on known context.** If deployment knows a state such as charging versus idle, condition on it.
   Evaluate each against the supervised upper bound (AUC 0.98). The question for the paper is how much of that gap a label-free method can close.
4. **Make the threshold label-free.** Set it as the (1 − α) quantile of scores on held-out *normal* calibration windows (split-conformal), with α the operator's false-alarm budget. This restores an honest "no attack labels" claim and comes with a finite-sample FPR guarantee (given exchangeable calibration data — another reason for per-host calibration). Compare with extreme-value (POT) thresholding.
5. **Report the right metrics.** AUROC and AUPRC (threshold-free), TPR at 0.1 % / 1 % / 5 % FPR, false alarms per hour per host, time-to-detect, all as mean ± std over ≥10 seeds with block-bootstrap confidence intervals, broken down by scenario, attacker mode and host.
6. **Run baselines on identical data.** Sum of squared z-scores, Mahalanobis, PCA reconstruction, Isolation Forest, OC-SVM, LOF, ECOD/COPOD, a plain autoencoder, an LSTM/TCN autoencoder on raw windows; plus supervised Random Forest/XGBoost as an upper bound. Delete Table VI or move the three TSG papers to related work as context only.
7. **Repair or rename the models.**
   - Autoencoder: implement the Jacobian penalty properly (one extra backward pass with a Hutchinson estimator, sketch in §7.4), or call it a regularised/denoising autoencoder. Replace BatchNorm with LayerNorm; early-stop on held-out normal reconstruction loss.
   - Deep SVDD: remove biases and affine BatchNorm, pre-train as an autoencoder, guard the centre away from zero — or drop it. On current evidence it lowers average AUC, so it stays only if a repaired version adds value beyond seed noise.
   - Fusion: standardise each score by its training-normal mean/std or empirical CDF, then average. No min–max. Equal weights unless an ablation justifies otherwise.
8. **Rebuild the features.** Log/robust scaling for magnitude features; remove the mean before the FFT; replace KL with a window-mean z-score and a Wasserstein distance to the reference; use all 25 samples; define windows in seconds rather than samples (sampling rates vary 20-fold); try multi-scale windows; add `time_diff`. Then prune by ablation.
9. **Add a decision layer.** CUSUM or k-of-n voting over consecutive window scores, with hysteresis on tier changes. This converts a noisy per-window FPR into a controllable false-alarm rate and gives the mitigation tiers stable inputs.
10. **Consider a little supervision, honestly labelled.** The supervised result says labels are informative. A semi-supervised method (Deep SAD, or one-class plus a handful of labelled attacks) is legitimate if called that. Pair it with leave-one-attack-type-out so the zero-day question is answered for it too.
11. **Evaluate mitigation or stop claiming it.** See §6 item 6 for a tractable evaluation.
12. **Correct the text**: dataset nature, feature list, loss, environment, importance method, related-work facts, every reference; remove "first", "production-ready", "real attacks", "zero-day" unless demonstrated.

---

## 6. What more can be done

Ranked by value for effort. Items 1–4 are close to mandatory; 5–8 are where genuine novelty is available; 9–13 are journal-extension material.

1. **A proper CICEV2023 benchmark.** All 16 configurations × 4 hosts, four evaluation protocols, classical and deep baselines. I found no published leakage-free protocol for the HPC part of this dataset. The protocol plus the measured gap is a contribution in itself: random-window splits give AUC 0.99, chronological splits 0.72, and pooled one-class detection across scenarios ≤ 0.59, while supervised detection stays at 0.98 (§3).
2. **Label-free calibrated thresholds** (conformal / EVT) with achieved-versus-target FPR tables. Turns "unsupervised" from a slogan into a measured property.
3. **Sequential detection** with operational metrics: detection delay versus false alarms per hour (the ROC of an operations team).
4. **Use the unused signals.** `time_diff` per authentication event and the per-symbol overhead in `TOP.json`; compare hand-crafted features against a small 1D-CNN/TCN/LSTM autoencoder on raw multi-channel windows.
5. **Flash crowd versus DDoS.** A benign surge is the main false-positive source for any anomaly detector at a charging site, and you already have a three-class CNN-BiLSTM-attention model and synthetic flash-crowd generation. Two ways to integrate: (a) a second-stage triage model that only runs on windows the one-class detector flags; (b) at minimum, a stress test reporting FPR under benign surges. This is the most distinctive angle you own.
6. **Mitigation with a measured outcome.** Model the authentication server as a queue with finite service rate; replay legitimate and attack request streams (the dataset's raw folders include `ev_authentication.csv`, `authentication_results.csv` and `attack_config.csv` per scenario, which I have not yet inspected in detail); apply the policy (none / binary block / five-tier with hysteresis / token bucket keyed on EV or CS identity) and measure legitimate-request success rate, latency and admitted attack volume. This also answers the attribution gap in C2.
7. **Cross-dataset validation.** CICEVSE2024 was captured on real hardware (a commercial charger and a Raspberry-Pi EVSE), includes HPC and kernel-event logs for the latter, and covers 16 attacks including reconnaissance, DoS, backdoor and cryptojacking. CICEV2025 adds ISO 15118/OCPP traffic with eight attack variants. A recent survey excluded CICEV2023-only work on the grounds that CICEVSE2024 is more comprehensive — reviewers will ask for it.
8. **Stealthy attackers.** Evaluate the Gaussian mode separately and as the held-out condition; add low-rate attacks, and training-set contamination (a few percent of unlabeled attacks in the "normal" data).
9. **Explainability that matches the model.** Per-feature reconstruction-error attribution comes free with an autoencoder; add SHAP on the fused score. Use real permutation importance.
10. **Drift and adaptation.** Rolling recalibration of the conformal threshold; per-host baselines; federated training of the autoencoder across stations (two of your reference PDFs are federated-learning IDS papers to position against).
11. **Edge deployment study.** ONNX + int8 quantisation, memory and energy on Raspberry-Pi-class hardware, and the overhead of the `perf` collection itself.
12. **Unify with the CMA work.** A two-layer charging-station defence: system layer (authentication DDoS from counters) and session layer (charge manipulation from session parameters, with your market-cost impact model). That is a journal-length paper.
13. **Own data.** A small testbed with an open-source charging stack and `perf stat`, or field data from an industry partner, would answer the "simulated dataset" objection directly.

---

## 7. Implementation plan

Effort figures assume one person at roughly 15–20 hours a week. They are estimates, not measurements.

### 7.1 Target repository layout

```
ev/
├── amtead/
│   ├── data/        cicev2023.py (trace loader + metadata + dedupe)   windows.py   splits.py
│   ├── features/    stat48_v1.py (frozen, for reproducing the old table)   v2.py
│   ├── models/      autoencoder.py   deep_svdd.py   seq_ae.py   baselines.py
│   ├── scoring/     fusion.py   calibration.py (quantile / conformal / EVT)   sequential.py (CUSUM, k-of-n)
│   ├── mitigation/  policy.py   queue_sim.py
│   ├── eval/        metrics.py   protocols.py   bootstrap.py
│   └── inference.py (the single scoring path used by eval, production and simulator)
├── configs/         *.yaml  (data, features, model, protocol, seeds)
├── scripts/         train.py   evaluate.py   run_benchmark.py   make_figures.py   export_onnx.py
├── tests/
├── paper/           main.tex   references.bib   figures/ (generated only by make_figures.py)
└── simulator/
```

### 7.2 Phases

**Phase 0 — Hold and correct (1–2 days)**
| Task | Done when |
|---|---|
| Tag the current state (`v0-as-audited`); do not circulate the current PDF | tag pushed |
| Replace the three wrong references, remove the unlocatable one, verify every DOI (Appendix A) | each entry checked against the publisher page |
| Correct dataset description, environment, author block, acknowledgements | text matches §2 B6, B7, F |
| Add a notice to the README and the Hugging Face page that results are under revision | visible |
| Decide framing (see §7.6) | written down |

**Phase 1 — Data layer and reproducibility (week 1)**
| Task | Files | Done when |
|---|---|---|
| Trace loader: one trace per (scenario, host, label); sorted files; no concatenation; no truncation; scenario metadata; sampling rate | `data/cicev2023.py` | 16 configs × hosts load with a summary table |
| Integrity pass: stream-length checks, duplicate/label-conflict detection, exclusion list | same | conflicts listed and excluded; checked against the CIC original |
| Windowing with `trace_id` and time index; configurable length/stride | `data/windows.py` | — |
| Splits: blocked-with-gap, group-by-trace, leave-one-scenario / attack-type / host-out | `data/splits.py` | unit test proves zero shared raw samples across splits |
| Seeds (python, numpy, torch), YAML configs, one JSON record per run (git SHA, config, metrics) | `scripts/`, `configs/` | two runs with the same seed give identical metrics |
| Tests + CI | `tests/`, GitHub Actions | green on push |
| Keep the old pipeline runnable as `stat48_v1` + `legacy_random_split` | — | old table still reproduces, labelled "legacy" |

**Phase 2 — Evaluation protocol and baselines (week 2)**
| Task | Files | Done when |
|---|---|---|
| Metrics: AUROC, AUPRC, TPR@FPR, per-host/scenario, false alarms/hour, block-bootstrap CIs | `eval/metrics.py`, `eval/bootstrap.py` | — |
| Time-to-detect: splice normal → attack traces of the same host to create onsets | `eval/protocols.py` | delay distribution reported |
| Frozen inference path; remove all batch min–max | `inference.py` | single-window and batch scoring agree to 1e-6 |
| Baselines (list in §5 item 6) behind one interface | `models/baselines.py` | — |
| Benchmark runner: methods × protocols × 10 seeds | `scripts/run_benchmark.py` | Table T2 generated from one command |

**Phase 3 — Model v2 (weeks 3–4)**
| Task | Done when |
|---|---|
| **Context-relative normal (§5 item 3)**: per-host robust standardisation → per-host-type models → self-relative features → counter ratios, each added separately | Table: pooled vs each step, on the all-scenario chronological protocol, against the supervised upper bound |
| Features v2 (§5 item 8) with per-group ablation | ablation table T3 |
| Autoencoder: true contractive penalty or renamed; LayerNorm; early stopping | training curves on held-out normals |
| Deep SVDD: fixed (no bias, pre-train) or removed | ablation shows contribution with CI |
| Fusion by training-normal standardisation / rank averaging | — |
| Label-free threshold: conformal quantile and EVT, calibrated per host | Table T4: target vs achieved FPR per protocol |
| Raw-window sequence autoencoder as a competitor | row in T2 |
| Optional: semi-supervised variant (Deep SAD) with leave-one-attack-type-out | row in T2, labelled as semi-supervised |
| **Gate:** on the all-scenario chronological protocol and leave-one-attack-type-out, the label-free detector reaches AUC ≥ 0.85 and beats the best classical baseline by more than the seed spread | if not → framing B in §7.6 |

**Phase 4 — Decision layer and mitigation (weeks 5–6)**
| Task | Done when |
|---|---|
| CUSUM / k-of-n over window scores; hysteresis on tiers | delay vs false-alarms/hour curve |
| Calibrated score → tier mapping from cost assumptions (document them) | tier edges derived, not chosen |
| Queue simulator for the authentication service; replay legitimate + attack arrivals | `mitigation/queue_sim.py` |
| Policies: none, binary block, 5-tier, token bucket per identity | Table T5: legitimate success rate, latency, admitted attack volume |
| Flash-crowd stress test (and optional second-stage triage model) | FPR under benign surge reported |

**Phase 5 — Generalisation and robustness (weeks 6–8)**
| Task | Done when |
|---|---|
| CICEVSE2024 EVSE-B host data loader; same protocols | Table T6 |
| CICEV2025 if host-side signals are available; otherwise document why not | — |
| Gaussian-mode and low-rate attack breakdowns; training contamination 1–5 % | robustness table |
| Rolling recalibration experiment for drift | plot |

**Phase 6 — Paper rewrite (weeks 8–9)**
- New structure: problem and threat model → data and its limits → method → **evaluation protocol** → results (T2–T6) → mitigation study → limitations.
- An actual architecture figure; at most 6 figures, each generated by `make_figures.py` from run records.
- Contributions restated as what was shown. No "first", no "production-ready", no "real attacks".
- Related work rebuilt: HPC-based intrusion/malware detection; one-class deep anomaly detection; EV-charging IDS on the CIC datasets; DDoS mitigation. Expect 30–40 verified references.
- A reproducibility statement with commit hash, seeds, and the command that regenerates every table.

**Phase 7 — Engineering (in parallel, ~1 week total)**
- Rewrite `amtead_production.py` on top of `inference.py`; real test on held-out windows in CI.
- `state_dict` + JSON instead of pickles; ONNX export; latency benchmark script.
- Simulator reads frozen constants from the model card; add a banner stating the protocol.
- Remove duplicate `models/` directory and stale copies; add LICENSE; consolidate the four local code folders into the one repo.

### 7.3 Tables the paper needs

| ID | Content |
|---|---|
| T1 | Dataset summary by scenario and host: traces, samples, windows, exclusions |
| T2 | All methods × four protocols: AUROC, AUPRC, TPR@1 % FPR, mean ± std over 10 seeds |
| T3 | Ablation: feature groups, autoencoder / SVDD / fused, window length |
| T4 | Label-free calibration: target vs achieved FPR; false alarms per hour |
| T5 | Mitigation policies: legitimate success rate, latency, admitted attack volume |
| T6 | Cross-dataset (CICEVSE2024 host data) |
| T7 | Footprint: parameters, model size, per-window latency (laptop CPU, edge board) |

### 7.4 Code sketches for the key fixes

Leak-free split (per trace, with a gap):
```python
def blocked_split(n_samples, window=25, stride=5, frac=(0.6, 0.2, 0.2)):
    ends = np.arange(window, n_samples + 1, stride)          # window = [end-window, end)
    a, b = int(frac[0] * n_samples), int((frac[0] + frac[1]) * n_samples)
    train = ends[ends <= a]
    val   = ends[(ends - window >= a) & (ends <= b)]         # starts after train ends
    test  = ends[ends - window >= b]
    return train, val, test
```

Frozen scoring with a label-free threshold:
```python
class Scorer:
    def fit_calibration(self, s_ae_normal, s_svdd_normal, alpha=0.01):
        self.mu = np.array([s_ae_normal.mean(), s_svdd_normal.mean()])
        self.sd = np.array([s_ae_normal.std(),  s_svdd_normal.std()]) + 1e-12
        z = self._fuse(s_ae_normal, s_svdd_normal)
        n = len(z)                                           # use non-overlapping calibration windows
        self.tau = np.quantile(z, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))
    def _fuse(self, s_ae, s_svdd):
        return ((np.stack([s_ae, s_svdd], 1) - self.mu) / self.sd).mean(1)
    def score(self, s_ae, s_svdd):                           # works for a single window
        z = self._fuse(np.atleast_1d(s_ae), np.atleast_1d(s_svdd))
        return z, z > self.tau
```

A real contractive penalty (unbiased estimate of ‖J_f(x)‖²_F, one extra backward pass):
```python
x = x.requires_grad_(True)
z = encoder(x)
v = torch.randn_like(z)
(jtv,) = torch.autograd.grad(z, x, grad_outputs=v, create_graph=True)
contractive = jtv.pow(2).sum(dim=1).mean()
loss = F.mse_loss(decoder(z), x) + lam * contractive
```

Sequential decision with hysteresis:
```python
def cusum(z, k, h):                 # z: standardised scores in time order
    s, alarms = 0.0, []
    for t, zt in enumerate(z):
        s = max(0.0, s + zt - k)
        if s > h:
            alarms.append(t); s = 0.0
    return alarms
```

### 7.5 Timeline

| Week | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Phase 0 hold/correct | ■ | | | | | | | | |
| Phase 1 data + repro | ■ | | | | | | | | |
| Phase 2 protocol + baselines | | ■ | | | | | | | |
| Phase 3 model v2 | | | ■ | ■ | | | | | |
| Phase 4 decision + mitigation | | | | | ■ | ■ | | | |
| Phase 5 generalisation | | | | | | ■ | ■ | ■ | |
| Phase 6 rewrite | | | | | | | | ■ | ■ |
| Phase 7 engineering | | ■ | | ■ | | ■ | | | |

**Shortest defensible path (about 5 weeks):** Phases 0, 1, 2, the autoencoder/fusion/threshold parts of 3, and 6. That yields a correct conference paper on CICEV2023 alone. Phases 4–5 turn it into a journal paper.

### 7.6 Decisions that are yours

1. **Framing.** Two options:
   - **(A) Method paper:** context-aware, label-free, calibrated detection with a sequential decision layer and evaluated mitigation. Viable only if Phase 3's gate is passed.
   - **(B) Benchmark-and-analysis paper:** a leakage-free protocol for HPC-based EV-charging intrusion detection, and the finding that pooled one-class detection collapses while supervised detection does not. It would add how far per-host baselining recovers, and a lightweight deployable detector. Viable whatever the gate shows.

   After §3 Part 4, I think (B) is the more likely outcome and still a solid paper. (A) becomes possible only if the context-relative step closes most of the gap to 0.98. Phases 0–2 are identical for both, so the decision can wait until the Phase 3 table exists.
2. **How strict "unsupervised" must be.** If the claim matters, thresholds and fusion must use normal data only (§5 item 4). If a small labelled set is acceptable, say "semi-supervised" and consider Deep SAD.
3. **Whether to fold in the flash-crowd work** (§6.5) now or keep it for a follow-up.
4. **Whether real data is obtainable** through your co-author's side; it changes how much weight cross-dataset validation has to carry.
5. **Target venue and date**, which fixes whether the 5-week or the 9-week path applies.

### 7.7 First five working days

1. Fix references, dataset description and environment in `main.tex` (no experiments needed).
2. Write the trace loader and print the T1 summary; confirm the duplicate traces against the CIC original.
3. Implement the blocked split and its no-overlap test.
4. Move scoring to a single frozen `inference.py`; make the production class and simulator call it.
5. Repeat §3 Part 4 with per-host robust standardisation and with separate charging-station / grid-server models; add Isolation Forest and the supervised forest as anchors. That table tells you which framing you are writing.

---

## Appendix A — Reference corrections

Checked against the PDFs in this folder (`Paper1_CS.pdf`, `Paper2_CS.pdf`, `Paper3_CS (1).pdf`) and web search.

| Key | In `references.bib` | Actual |
|---|---|---|
| `jahangir2024` | "…Smart Electric Vehicle Charging **Systems and Their Detection**", pp. 4521–4535, DOI 10.1109/TSG.2024.3371234 | H. Jahangir, S. Lakshminarayana, H. V. Poor, "Charge Manipulation Attacks Against Smart Electric Vehicle Charging **Stations and Deep Learning-Based Detection Mechanisms**", IEEE TSG 15(5), Sept. 2024, starts p. 5182, DOI **10.1109/TSG.2024.3401090** |
| `kabir2021` | Kabir, **Md Enamul**; Ghafouri, **Maryam**; Moussa, **Baher**; Assi — "Two-Stage Protection for EVSE Switching Attacks in Electric Vehicle Charging Infrastructure", pp. 4340–4353, DOI …3078432 | **Mohammad Ekramul** Kabir, **Mohsen** Ghafouri, **Bassam** Moussa, Chadi Assi, "A Two-Stage Protection Method for Detection and Mitigation of Coordinated EVSE Switching Attacks", IEEE TSG 12(5), Sept. 2021, starts p. 4377, DOI **10.1109/TSG.2021.3083696** |
| `girdhar2022` | Girdhar, **Mayank**; Hong, **Jin**; Lee, **Hyunguk**; Song, Tae-Jin — "HMM-Based Anomaly Correlations for Securing EV Charging Infrastructure", pp. 3912–3926, DOI …2022.3165487 | **Mansi** Girdhar, **Junho** Hong, **Hyojong** Lee, Tai-Jin Song, "Hidden Markov Models-Based Anomaly Correlations for the Cyber-Physical Security of EV Charging Stations", IEEE TSG 13(5), Sept. 2022, starts p. 3903, DOI **10.1109/TSG.2021.3122106** |
| `alahakoon2022` | Alahakoon & McCann, "A Comprehensive Survey on Security in Smart Grid", IEEE Access 2022 | Could not be located. Similar real titles exist with different authors. Replace with a verified survey. |
| `kotsiopoulos2021` (uncited) | Applied Sciences 11(17):7982 | Published in *Computer Science Review*, vol. 40, 2021, art. 100341 |
| `kim2023` | PST 2023, pp. 1–9 | Title, authors, venue and year confirmed; verify the DOI on IEEE Xplore |

Eight of the 17 entries are never cited. Verify each remaining entry against the publisher's page before submission.

## Appendix B — Re-running the audit

```
cd audit
python exp1_reproduce.py  <dataset_root> <repo_dir> <repo_dir>/models_best/amtead_ensemble.pkl cache
python exp2_cleaneval.py  <dataset_root> <repo_dir> <repo_dir>/models_best/amtead_ensemble.pkl cache
python exp3_dataset_extras.py <dataset_root>
```
`<dataset_root>` is the kagglehub cache folder ending in `…/secure-intrusion-detection-ddos-attacks-profiling/versions/5`; `<repo_dir>` is `code/` or a clone of the repo. On a laptop CPU, exp1 takes ~3 min and exp3 ~1 min. Exp2 takes ~85 min, mostly feature extraction (~25 ms per window with the current extractor) and the Part 4 training. Logs of the runs behind this report are `audit/exp1_out.txt`, `audit/exp2_out.txt` (+ `exp2_results.json`) and `audit/exp3_out.txt`.

## Sources

- [CICEV2023 dataset page, Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/cicev2023.html)
- [Detecting false authentication attacks in smart grid EV charging systems (UNB thesis; CICEV2023 limitations, CICEV2025)](https://unbscholar.lib.unb.ca/handle/1882/38549)
- [CICEV2025 dataset page](https://www.unb.ca/cic/datasets/cicev-2025.html)
- [EVSE Dataset 2024 (CICEVSE2024) page](https://www.unb.ca/cic/datasets/evse-dataset-2024.html)
- [Cybersecurity of Electric Vehicle Charging Infrastructure: Recent Advances, Open Challenges, and Future Directions (survey)](https://arxiv.org/pdf/2605.24190)
- [Machine Learning and Deep Learning in smart manufacturing: The Smart Grid paradigm (Zenodo record)](https://zenodo.org/record/4661095)
- [A Comprehensive Survey on the Cyber-Security of Smart Grids (closest real match to the unlocatable reference)](https://web3.arxiv.org/pdf/2207.07738)

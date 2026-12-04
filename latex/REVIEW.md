# Internal review of the AMTEAD manuscript (before submission)

The review was written as a critical conference reviewer would write it. Each issue that could lead to
rejection is listed with the change made in `main.tex`.

| # | Issue a reviewer would raise | Severity | Fix |
|---|---|---|---|
| 1 | The paper refers to an earlier "first version", "this version", a "revised AMTEAD" and a "v1 architecture". A submission must stand on its own. | Reject | All revision framing removed. The leakage experiment is now a self-contained case study (§IV, "How Much a Conventional Protocol Overstates"). Tables and figures now say "AMTEAD", "CAE+DeepSVDD" and "AMTEAD+DeepSAD". |
| 2 | The related-work claims do not match the cited papers. Jahangir et al. use an *unsupervised* detector, not a semi-supervised one. The accuracies and delays attributed to them (70–95 %, 30 % FN, 92 %, 6–30 % FN, 20–35 s, 350 kW, 96 ms, "~10 features") cannot be traced to the papers. | Reject | The paragraphs were rewritten from the papers' abstracts and metadata. The comparison table now compares only design properties that the papers state (attack, signal, model, evaluation setting, response). |
| 3 | The proposed method is not the best on the headline metric: LOF beats AMTEAD on blocked AUROC, and Isolation Forest beats it on LOATO. Why propose the ensemble? | Major | §V "Ensemble vs. Individual Models" now states this openly and justifies the fusion by the operating point: AMTEAD's FPR at the conformal threshold is lower than LOF's on every protocol (0.64 vs 1.22, 4.16 vs 4.68, 12.94 vs 19.23, 9.36 vs 29.65 %). The two-sided form is what stops the sequence branch from being inverted. A wrong claim that AMTEAD is "not inverted on the grid server" *in contrast to LOF* was removed: LOF on its own reaches 0.885 there. |
| 4 | Several hand-typed numbers were wrong (recomputed from the raw logs and traces). | Major | Legitimate load with Gaussian off: "about 14 req/s" became 14–29 req/s (median 19). Flood: 236–293 req/s. Attack-run rates: 187–198 legitimate plus 19–43 attack req/s. Normal benign surge: 105–110 req/s. "Sevenfold" became "about six" (19 vs 109). End-of-run load: "1.5–2.5×" became 2.3–2.9× the run median. The scope of the conventional baseline: "1 of 32 folders" became 1 of 16 configurations. Latency: "about 5 ms" became "a few ms" (measured median 3.5 ms). TPR at 1 % FPR: "a third to a half" became 34–51 % blocked and 31–39 % LOATO, excluding ECOD. The 93.94 % is now called a favourable draw: 8 retrains give 85.0 ± 9.0 %, at most 92.2 %. |
| 5 | Table VI reports a "k-of-n" rule that is never defined. | Minor | The 3-of-5 rule and the single-window rule are now defined in §III "Graduated Mitigation and Sequential Alarm". |
| 6 | Contribution counts were inconsistent ("a semi-supervised" model, but two are listed). | Minor | Corrected: 7 classical, 5 neural, 2 semi-supervised and 2 supervised detectors, plus AMTEAD = 17. |
| 7 | The introduction used generic filler ("explosive growth", "cornerstone", "This is where…"). The contributions oversold ("Production-Ready", "Revised Ensemble Architecture"). | Minor | Introduction rewritten around the concrete problem and the CICEV2023 signal. Contributions renamed ("Two-Branch One-Class Detector", "Reproducible Implementation"). A paper roadmap was added. |
| 8 | The description of the dataset duplicates was vague, and the perf-based counter collection was not stated. | Minor | Now reads: "two pairs of grid-server traces contain identical counter data but carry opposite labels". Linux `perf` profiling per host process is now stated, as described on the CIC dataset page. |
| 9 | Bibliography: CICEV2023 had unverified author first names and DOI, and ECOD and Arp et al. had no pages. | Minor | CICEV2023 is cited exactly as the CIC dataset page prints it, with the IEEE CSDL link. Pages added: ECOD 12181–12193, Arp et al. 3971–3988. |
| 10 | The acknowledgments thanked "the reviewers" before review, and named funding bodies that cannot be verified. | Minor | Replaced with a plain thanks to CIC for releasing the dataset. |

## Open points for the authors (not fixed in the text)

- **Length.** The PDF is 12 pages. Many IEEE conferences allow 6–8 pages. Check the target venue's
  limit. Candidates to cut or move to the repository: Table VII, Fig. 10 (robustness) and Table IV
  (context scaling).
- **AI-use disclosure.** IEEE requires that the use of AI-generated text, figures or code be disclosed
  in the acknowledgments, with the tool named and the sections listed. A placeholder comment is in
  `main.tex`. Add the statement before submission.
- **Title wording.** "Advanced" in the title is a subjective qualifier that some reviewers dislike. It
  was kept because the title is the authors' choice.
- **Second dataset.** The strongest remaining reviewer objection is that all results come from one
  test bed with four hosts. The limitations section says so.

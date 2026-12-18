# Experiment 43 — clean-email adaptation and calibration

**Completed and frozen; not an independent benchmark and not a robustness run.** The 160-email external candidate was not scored. This report is an aggregate-only rendering of saved results; integration did not retrain or run inference.

## Method and data

Historical synthetic-trained DistilBERT checkpoints from Exp40, matched per seed (42, 123, 2026), were compared before and after partial adaptation on real-email development data. The final transformer block and head were adapted for one fixed CPU epoch at 256 tokens (batch 8, AdamW 2e-5, weight decay .01). The binary pool excluded 31 bulk/spam and 25 uncertain examples. Four additional development rows were removed for qualifying historical/holdout similarities. Resulting pool: 380 messages, grouped into 228 training, 76 calibration, and 76 diagnostic. Each diagnostic run used 41 legitimate and 35 phishing examples. No qualifying similarity crossed the reconstructed development partitions.

Calibration was performed only on the designated calibration split using the prespecified FPR cap of .05. Original calibrated cutoffs (42/123/2026) were .99/.99/.98; adapted cutoffs were .55/.70/.80. All were frozen before diagnostic evaluation. At fixed cutoff both model families used .50. Source information and annotation evidence were not model features.

## Diagnostic results

| Arm | F1 (mean ± sample SD) | Precision | Recall | FPR | CPU forward ms/email |
|---|---:|---:|---:|---:|---:|
| A Original, cutoff .50 | .713 ± .041 | .556 ± .051 | 100.0% ± 0.0 | 69.1% ± 13.4 | 303.2 ± 8.4 |
| B Original + calibration | .812 ± .029 | .927 ± .004 | 72.4% ± 4.4 | 4.9% ± 0.0 | 303.2 ± 8.4 |
| C Adapted, cutoff .50 | .861 ± .018 | .897 ± .016 | 82.9% ± 2.9 | 8.1% ± 1.4 | 294.8 ± 19.4 |
| D Adapted + calibration | .839 ± .012 | .921 ± .015 | 77.1% ± 2.9 | 5.7% ± 1.4 | 294.8 ± 19.4 |

| Seed | A TN/FP/FN/TP | B | C | D |
|---|---|---|---|---|
| 42 | 10/31/0/35 | 39/2/11/24 | 38/3/7/28 | 38/3/7/28 |
| 123 | 9/32/0/35 | 39/2/10/25 | 37/4/6/29 | 39/2/9/26 |
| 2026 | 19/22/0/35 | 39/2/8/27 | 38/3/5/30 | 39/2/8/27 |

**Ablation.** At fixed cutoff, adaptation (C−A) gained .148 F1, lost 17.1 percentage points of recall and reduced FPR by 61.0 points. Original calibration (B−A) gained .099 F1 and reduced FPR by 64.2 points at a recall cost of 27.6 points. Calibrating after adaptation (D−C) reduced FPR by 2.4 points but reduced F1 by .022 and recall by 5.7 points. Among calibrated arms (D−B), adaptation gained .027 F1 at +0.8 points FPR. See the [aggregate metrics](../../benchmark_next/exp43_diagnostic_aggregates.json) for paired means/SD, per-seed cutoffs and matrices.

All eligible positives were from Nazario while legitimate messages were Enron/CEAS. The diagnostic can therefore favor source artifacts. Annotation was AI-assisted and owner-reviewed, not independently verified. Newly missed phishing at the adapted fixed cutoff was concentrated in short Nazario messages. Repeated false positives were concentrated in the small CEAS subset. Latency is forward-pass CPU time excluding tokenization, not end-to-end cost and not comparable to historical Qwen or URL pilot timing. These results do not establish authentic external generalization or the professor's comparative adversarial question.

## Reproducibility

Source and configuration are in this directory; the [frozen protocol](PROTOCOL.md) defines the split and calibration. The saved run used Python 3.11.9, PyTorch 2.15.0 (CPU), Transformers 5.23.0, and four Torch threads. Observed component versions are described separately from a cross-platform lock. Reproducing training is optional, not part of integration, and needs authorized private access to the original project inputs and the matching weights. Always choose a new private output directory. From a checkout that also contains those private inputs:

    python -B scripts/exp43_clean_v1/run.py --config scripts/exp43_clean_v1/config.json --out reports/exp43_clean_v1_reproduction

To verify committed results **without training, labels or models**, run:

    python -B -m unittest discover -s tests -p test_research_integration.py

The public tree intentionally omits private data, annotations, fingerprints, per-row predictions, exact cohort manifests, checkpoints and their private identity logs. Git history is preserved; this change does not restore historic files removed for privacy.

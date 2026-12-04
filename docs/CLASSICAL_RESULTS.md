# Experiment 42: historical URL-feature comparison

Provenance: feature/url-classifier at 58bee00. This is a sanitized archive of [recorded aggregate results](../benchmark_next/historical_exp42_aggregates.json), not a new experiment. The published comparison used an 80-message CEAS-only pilot (40/40) with corpus labels; the positive class is not independently verified phishing. Presence of a URL was reported for 72.5% of negative and 70% of positive messages. That alone does not rule out confounding. The historical exact-overlap test was reported as zero against three partitions, but no near-duplicate audit was run for this comparison at the time.

| Frozen historical system | Cutoff | Clean F1 | Recall | FPR | Median latency (ms) |
|---|---:|---:|---:|---:|---:|
| URL logistic regression | .50 | .553 | .525 | .375 | .693 |
| URL random forest (three seeds) | .50 | .497 ± .078 | .358 ± .072 | .075 | 28.21 |
| Historical TF-IDF + logistic regression | .44 | .644 | .700 | .475 | .829 |

URL LR clean TN/FP/FN/TP was 25/15/19/21; TF-IDF was 21/19/12/28. The RF summary above is a seed mean; the historical report also gave an illustrative RF matrix, which is not a pooled three-seed confusion matrix. The archived conditional representation-flip summaries retain denominators and undefined entries without presenting them as validated attacks. URL presence, weak corpus labels, and input normalization limit interpretation. Do not rank these figures against Qwen, Experiment 43, or the unrun Spanish study.

Offline reproduction of the archived table:

    python -B benchmark_next/replay_completed.py --experiment exp42

This is a result replay, not a new fit. The existing source includes the frozen URL feature and model definitions. The original model preparation used fingerprinted synthetic train/validation partitions only for fitting and threshold selection. Historical checkpoints and private inputs are excluded from this publishable checkout. The separate private recovery helper is not required for replay and is not part of the final evaluation.

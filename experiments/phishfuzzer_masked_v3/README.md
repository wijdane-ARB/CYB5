# CYB-5 — English PhishFuzzer masked-v3 exploratory evaluation

Contribution: Wijdane AARROUB, Master SDIA, ENSET Mohammedia. Completed 17 December 2026.

## Scope and scientific interpretation

This is a **local exploratory** experiment, not a formally approved benchmark. The execution report explicitly records that formal protocol approval and independent-review attestations were not established. The reported supervisor verbal agreement is not presented as written approval of this exact run. No training or recalibration was performed on the external cohort.

- 156 selected English emails, publisher labels only: 85 phishing, 71 valid.
- 22 exclusions from 178; eight duplicate-group rows, twelve safety-rejected representatives, one public overlap and one duplicate of a rejected representative.
- Masked representation v3; clean-only (no generated evasion variants). No inference on the 47-record unchanged-text subset.
- Five configurations: synthetic TF-IDF/LR (one run, cutoff .44), original DistilBERT fixed and calibrated, adapted DistilBERT fixed and calibrated (three seeds: 42, 123, 2026; fixed cutoff .5; validation-derived calibrated cutoffs).
- All 13 expected trials completed. Checkpoint and runtime identity are described in the aggregate execution evidence.
- Do not compare these scores as a common leaderboard against the teammates' separate 178-record results. Differences in representation, cohort and labels constrain conclusions. Publisher labels are not independent ground truth. Prior PhishFuzzer exposure and masking must be acknowledged.

## Main results (percentages)

| Configuration | F1 | Recall | FPR |
|---|---:|---:|---:|
| TF-IDF + LR | 50.79 | 56.47 | 78.87 |
| Original DistilBERT | 64.96 | 83.14 | 86.85 |
| Original calibrated | 43.21 | 38.04 | 45.54 |
| Adapted DistilBERT | 52.03 | 53.33 | 61.97 |
| Adapted calibrated | 48.44 | 45.49 | 50.23 |

DistilBERT statistics are means across the three frozen seeds; empirical paired-bootstrap intervals are conditional on those seeds and the selected records. Always-phishing F1 is 70.54% and FPR is 100%; F1 alone is not a meaningful operational decision rule.

## Files

- `evidence/per_seed_metrics.csv`: aggregate counts and metrics for the thirteen trials, no row-level predictions.
- `evidence/aggregate_metrics.csv`: five configuration summaries.
- `evidence/aggregate_review.json`: aggregate statistics, paired intervals and review summary from execution.
- `evidence/execution_report.json`: completed-run scope, input/lock/image hashes and runtime package versions.
- `make_figures.py`, `requirements-plot.txt`, `figures/`: aggregate-only plotting source, dependencies and outputs.
- `verify_results.py`: independently checks counts, roster and standard metrics against the aggregate CSVs.
- `SHA256SUMS.txt`: checksums of the supplied reproducibility package's files (before adding the locally archived evaluator).

## Reproduce the figures and check results

From this directory, in a Python environment with the declared plotting packages:

```sh
python -m pip install -r requirements-plot.txt
python -B verify_results.py
python -B make_figures.py
```

For full computational provenance, the experiment owner should add the **actual successful local evaluator** (`CYB5_local_evaluation_fixed.py`, renamed `CYB5_local_evaluation.py` if desired) and its SHA-256. Inspect it for embedded private values first. Do not substitute a reconstructed evaluator or claim its checksum matches the original execution unless verified. The evaluator should be documented as a local exploratory run, not a formal approval-controlled runner. Access to the original hash-pinned private payload, trusted frozen model files and exact runtime is necessary to reproduce inference; this package reproduces the aggregate analysis and figures without them.

Do not commit email bodies (even masked), sample IDs, individual scores, raw data, credentials, live links, private inspection/review files, or unlicensed model artifacts. Keep the private inputs and any actual execution logs locally. The upstream corpus and models retain their respective licenses.

No claim of independently reviewed, officially authorized execution is made here. A future confirmatory test requires a prespecified common cohort and paired, semantics-preserving variants across model families.

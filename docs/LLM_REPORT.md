# Historical Qwen exploratory pilot

Provenance: feature/llm-detector at 91c5be4. This is a sanitized archive of the historical report and [aggregate export](../benchmark_next/historical_qwen_aggregates.csv), not a new run or the same cohort as Experiment 42. No per-message output, corpus digest, case fixture, or private notebook is included.

- Qwen 2.5 7B Instruct, Q4_K_M; Ollama 0.40.19, local GPU T4, batch 1, temperature 0, context 8192 and output cap 32 tokens. The prompt was frozen. The historical GPU run had 640/640 strict responses and no transport failures. An earlier CPU attempt was discarded after 612 transport failures; do not conflate them.
- The pilot used the previously inspected 160-email Exp38/41 corpus (80 Nazario positive, 80 CEAS negative). Sources determine labels; these are corpus labels and not independent verification. Four views of the same 160 messages are not 640 independent observations.

| Historical view | Eligible positives | TN / FP / FN / TP | F1 | FPR | Median latency (s) | Detected to missed / eligible previously detected |
|---|---:|---:|---:|---:|---:|---:|
| Clean | — | 79 / 1 / 17 / 63 | .875 | .0125 | .587 | — |
| Lexical proxy | 42 | 79 / 1 / 16 / 64 | .883 | .0125 | .485 | 0 / 36 |
| Neutral markup | 80 | 79 / 1 / 17 / 63 | .875 | .0125 | .440 | 0 / 63 |
| URL representation | 13 | 79 / 1 / 15 / 65 | .890 | .0125 | .385 | 0 / 9 |

Clean recall was .7875, precision .984375 and p95 latency 1.919 s. The full aggregate CSV retains intervals, conversion counters, and latency/cost fields. Clean was evaluated first, so order/cache can explain part of its timing. Very small conditional denominators and unvalidated historical transformations prevent robustness claims. The apparent F1 changes came from just a few missed-to-detected events.

Offline reproduction of the archived table (no training, inference, message text or network):

    python -B benchmark_next/replay_completed.py --experiment qwen

Original experimental artifacts remain in their existing provenance locations. This command does not regenerate the historical transformed inputs or repeat historical inference.

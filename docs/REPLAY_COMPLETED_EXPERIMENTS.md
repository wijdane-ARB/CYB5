# Offline replay of completed result tables

These commands reproduce committed aggregate outputs; they do not train models, repeat private inference, regenerate historical transformed samples, or run the Spanish study. Run from the repository root with Python 3.11 or later. No network, dataset, or secret is needed.

| Completed main experiment or pilot | Command | Scope of retained result |
|---|---|---|
| Exp31 | python -B benchmark_next/replay_completed.py --experiment exp31 | Historical frozen SpaPhish evaluation |
| Exp38 | python -B benchmark_next/replay_completed.py --experiment exp38 | Historical, source-confounded pilot |
| Exp40 | python -B benchmark_next/replay_completed.py --experiment exp40 | Historical three-seed DistilBERT training/validation summary |
| Exp41 | python -B benchmark_next/replay_completed.py --experiment exp41 | Historical three-seed source-confounded pilot |
| Exp42 | python -B benchmark_next/replay_completed.py --experiment exp42 | Historical URL and TF-IDF comparison |
| Qwen pilot | python -B benchmark_next/replay_completed.py --experiment qwen | Completed historical T4 run; confounded corpus labels |
| Exp43 | python -B benchmark_next/replay_completed.py --experiment exp43 | Verified, frozen development diagnostic and ablations |

The optional [Exp43 private-input reproducibility documentation](../scripts/exp43_clean_v1/README.md) separately describes the original fitting run. It is not a prerequisite for checking the numbers or for integration. Full fresh inference of historical runs is not guaranteed by this public checkout: some original benchmark artifacts, models and runtime state are intentionally private. Exp39 is a historical threshold analysis within the pilot work, not a separate held-out benchmark. The Spanish mixed-origin [handoff](../benchmark_next/SPANISH_MIXED_HANDOFF.md) is explicitly pending and must not be presented as completed.

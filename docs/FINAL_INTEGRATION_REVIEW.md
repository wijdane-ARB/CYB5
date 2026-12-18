# Final research integration: provenance and review

**Scope:** a local review branch from public main ea09171. No external push or change to main is authorized here.

| Component | Imported source or verified evidence |
|---|---|
| Experiment 43 | Verified historical source/config; aggregate-only metrics and paired ablations; internal locked diagnostic, no common evaluation |
| Qwen detector | Selected model module, frozen configuration and prompt from feature/llm-detector at 91c5be4; no historical model weights or run record |
| URL LR/RF | Selected offline feature extractor and training definitions from feature/url-classifier at 58bee00; one external URL example replaced in a docstring, with parser logic unchanged; no datasets, original artifacts or historical adversarial runner |
| Historical TF-IDF and DistilBERT | Reused via local private artifact registry, never staged; published historical thresholds unchanged |
| Benchmarks | Aggregate local and external audits, distinct Spanish mixed-origin protocol, gated runners and public-safe tests; no English or authentic-only benchmark approved |

No new model fit, recalibration, prompt optimization, warm-up or comparison was performed for this branch. Diagnostic stats and known historical experiments are separate from planning. The Spanish protocol/manifest is frozen, but its comparative evaluation is **not run**. Do not treat a prepared runner, toy test, or reviewer approval of this branch as permission to score.

## Privacy exclusions

No raw mail, annotations, per-message predictions, candidate keys, corpus-derived record hashes, model/checkpoint files, private model identity registry, private manifests, release ZIPs, real destinations, secrets, or credentials. Source code may refer to local-only filenames or column names; it does not embed those data. Public documentation can cite a public corpus release digest, which is not a record identifier. Do not restore historical hash-based audit exports or notebooks containing private outputs. Selected code only; no wholesale upstream feature merge, old experimental attack runner, notebook, prompt attacks, or example suspicious links. Existing Git history is not rewritten and should be reviewed independently before any broader disclosure.

## Before any publication or run

- Review the exact feature-branch diff and approve it before any push or PR. Retain main at the prior tip until the review is complete.
- Obtain written instructor signoff and validate exact package/model versions inside a model-capable no-egress runtime. A test shell established isolation only. Establishing approval and isolation is separate from reviewing source code.
- For this checkout, bind its source bytes in a separate, fresh private registry using the existing artifacts. From the integration root:
      python -B benchmark_next/freeze_adapter_registry.py --project PRIVATE_PROJECT_ROOT --out PRIVATE_PROJECT_ROOT/models/final_integration_registry.json
  Do not overwrite the historical registry. The URL source docstring changed, not its features, built weights or cutoffs.
- After prerequisites, use the [Spanish-only handoff](../benchmark_next/SPANISH_MIXED_HANDOFF.md), then aggregate results without exporting per-message artifacts. Keep mixed-origin Spanish limits explicit.
- Plan to close experiments by December 11. If the gate remains shut, mark the common comparison not run. Final submission is December 16, 2026.

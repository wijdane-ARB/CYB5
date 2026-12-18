# Spanish mixed-origin comparison: handoff and execution gate

The authentic-only verdict in EXTERNAL_BENCHMARK_DECISION.md remains unchanged. SPANISH_MIXED_PROTOCOL.md defines a separate comparison of agreement with one published corpus's labels and sensitivity to benign LF/CRLF representation. This is not an English benchmark, authentic-only validation, or realistic adversarial evaluation.

## Prepare the cohort without running models

From the proposal root and with the existing verified private CSV, generate a new one-time private output directory under D:\CYB5\data. Never copy that directory, row IDs, manifests or raw/neutralized text to Git:

    D:\CYB5\.venv\Scripts\python.exe -X utf8 -B benchmark_next\prepare_spanish_mixed.py D:\CYB5 D:\CYB5\data\benchmark_candidates\spanish_mixed_v1_strict

An earlier local preparation was quarantined before scoring while checking link-token redaction. Do not use its manifest. Always verify the strict preparation script hash and protocol hash against the final private lock.

## Approval and isolation

1. Obtain written instructor approval covering this specific offline, inert, no-target study. Save that evidence privately.
2. Validate the exact model environment with no egress, before introducing benchmark input. A disposable no-network Docker test showed only a loopback interface and no default route. That test did not establish a model-capable offline image; confirm pinned Python dependencies and local Qwen server version and exact existing model digest inside the actual no-egress runtime. Verify CPU/GPU, memory, isolated loopback, and no host networking or remote model endpoints. In a container, expose no ports, mount inputs and model files read-only, and provide a fresh writable aggregate-output directory only. Do not stage private material or move the checkpoints to other services.
3. Keep the same cohort, no training, no threshold or prompt edits. Review and bind the written instructor approval, runtime evidence, private artifact registry and manifest lock to the Spanish-only runner and metric code with the private review record. This record is evidence of prerequisites, not a workaround for missing signoff.
4. In the validated, pinned isolated runtime, run the single benchmark entry point below. Paths are local to that runtime. No approval file is provided by this repository.

    python -B benchmark_next/run_spanish_mixed.py --documented-run-review PRIVATE_REVIEW.json --instructor-approval-evidence INSTRUCTOR_APPROVAL --isolation-evidence OFFLINE_RUNTIME_EVIDENCE --lock PRIVATE_LOCK.json --manifest PRIVATE_MANIFEST.csv --payload PRIVATE_INERT_VIEWS.csv --registry PRIVATE_REGISTRY.json --project PRIVATE_PROJECT_ROOT --out aggregate.json

At report time no model has scored the mixed-origin cohort. Record actual hardware, batches, warm-up, timing and expected limitations after a valid run; use only official final results. If these prerequisites remain unresolved at the December 11 target, do not change the gate. The fallback is to submit the verified Experiment 43 diagnostic, data audit and preregistered plan on December 16, with the comparative metric fields explicitly marked not run.

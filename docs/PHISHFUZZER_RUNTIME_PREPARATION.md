# PhishFuzzer English track: offline runtime preparation

## Status
This is a dependency and integrity inventory, not evidence of an isolated model run. No Docker image was pulled or built, no container or classifier was launched, and no English cohort was frozen. The existing December 6 kit is a reference for the Spanish study only. A separately reviewed English entry point and matching private manifest are needed before any execution approval.

| Layer | Frozen input | Verification and remaining action |
|---|---|---|
| Base | Linux/amd64, Python 3.11.9-slim-bookworm, `python@sha256:2856e6af199e8128161abd320575eb9b341f3b76f017b5d0c9cd364f60d8a050` | Official OCI metadata verified the pinned manifest and Linux/amd64 architecture; no layers pulled. Local image presence was not inspected in the actual runtime. |
| Wheels | Existing `requirements-linux-amd64.lock` (SHA-256 `4058a99314f34c201d7e5f6aafe0874256dbb2493b7c87aacf6532a2842d1212`) and `wheel-sources-linux-amd64.json` (SHA-256 `f41b18582cae4c8c403d0582b33b534cb0ce664bacf3524499e717ab0993e721`). | **48/48 complete and SHA-256 verified** in private staging. Four missing wheels resolved; 379,549,472 compressed bytes total. The lock itself was unchanged. |
| Linux Ollama | v0.40.17 Linux amd64 artifact, 1,545,470,208 bytes and SHA-256 `1df9d6228bac5a22e420b242708c0d10e5b886db97bab99d446a41760f4e79af`, confirmed using [the official release metadata](https://github.com/ollama/ollama/releases/tag/v0.40.17). | Official pin verified, but **archive incomplete**. A resumable partial is not an installable artifact; the full file cannot yet be hash-verified or extracted. |
| Existing model artifacts | Frozen Qwen, historical TF-IDF, four Exp42 bundles, Exp40/Exp43 checkpoints and tokenizers. | Earlier file-level checks verified the private artifacts against their pins. The Windows outer Ollama tag wrapper and the expected inner manifest differ; require the exact API-reported digest in the isolated Linux runtime rather than editing pins. No artifacts, manifests or checkpoints are included here. |

The direct Linux wheel pins are joblib 1.6.0, numpy 2.4.6, pandas 3.1.1, pyarrow 26.0.1, safetensors 0.8.0, scikit-learn 1.9.1, scipy 1.17.1, tokenizers 0.23.3, torch 2.15.0+cpu, and transformers 5.23.0. The 38 transitive pins are in the existing reviewed lock; do not synthesize replacement hashes or accept a different wheel under these names.

## Capacity and operation
Pre-staging snapshot: 31.75 GiB visible RAM (16.81 GiB free), 29.29 GiB free on the system volume and 37.15 GiB free on the project volume. These are observations, not post-download or container measurements. The pinned wheels and Ollama together require about 1.93 GB of compressed download; the base image is another approximately 48.7 MB compressed. Reserve approximately **12–20 GiB additional working space** for downloads, extraction, layers/cache and optional verified private model staging. Do not treat the estimate as measured peak use.

## Separate approval gates
1. Preserve the pinned public distribution digests and verify bytes of the full Linux inputs before making an offline build request. Do not commit those artifacts or private registries to GitHub.
2. After separate build/isolation approval, require the reviewed Linux/amd64 container configuration to deny networking, avoid pulls and host sockets, mount private input artifacts read-only, drop capabilities, and provide a fresh writable aggregate-only output directory. Verify the container and linked runtime locally with no candidate emails. A previous disposable network test does not attest this actual configuration.
3. Keep human decisions, candidate keys/URLs, manifest, and exact private runner paths outside GitHub. No classifier check until its independently reviewed gate permits it. Do not bypass the existing two-source admission rule: the English descriptive track needs its own reviewed entry point and scope.

## Newly completed wheel checks

| Distribution | Bytes | SHA-256 |
|---|---:|---|
| PyArrow 26.0.1 | 55016622 | `39cb0f2418282c24bea6ceda77b03e5a8f0a5766b63a8bf194d4e2a2c423548c` |
| SciPy 1.17.1 | 35349300 | `43af8d1f3bea642559019edfe64e9b11192a8978efbd1539d7bc2aaa23d92de4` |
| PyTorch CPU 2.15.0 | 209502657 | `cee15855a32ad89a9bb27b8a9d6e07a859dcd2e11ed1b5561f3d6206e31a103b` |
| Transformers 5.23.0 | 13336114 | `018e82fd07490ad5bb58414f65e31576033dc7f36bed10c574843f69b90991bf` |

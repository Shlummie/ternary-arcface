# Hugging Face release

Target: [shlummi/arcface-r100-ternary](https://huggingface.co/shlummi/arcface-r100-ternary).

**The current v0.3.0 release is public and verified**, at Hub commit
`0298051866694af95fead4aa779a98fa246c224b`: 33 files, 39,890,844 bytes.
Anonymous downloads matched every file hash. An independent installation of
the public wheel passed CPU bitwise output checks and both accurate/fast CUDA
embedding/example checks. The wheel includes the packed kernels, fast
cuDNN/cuBLAS path, and one-shape CUDA graph support. The model checksum and
tensor payload remain unchanged. See [RUNTIME_FAST.md](RUNTIME_FAST.md).

The published snapshot passed privacy scanning across 312 text/metadata
members, including the model header and nested wheel/research archive. An
extended scan also checked archive names/comments and image metadata, finding
zero known local identifiers or credential patterns. The anonymous profile uses
only `shlummi`, without personal social links or a biography. Anonymous Git
inspection confirms all three commits use `shlummi` with a Hugging Face no-reply
author email and the standard system committer. All 32 checks of the previously
removed identifying revision APIs/download URLs still return 404.

Current evidence is in `results/evidence/hf_fast_runtime_publication.json`,
`hf_fast_runtime_public_download_validation.json`,
`hf_fast_runtime_public_privacy_verification.json`, and
`hf_fast_runtime_public_git_and_history_verification.json`.
`hf_fast_runtime_publication_final_audit.json` binds these checks to the exact
public commit, package inventory, unchanged runtime source, and model checksum.

The earlier cleaned v0.1.1 release was public and verified at Hub commit
`70a64299e8ef49b5e4dc97dfef707595d2eb1353`: 26 files, 39,653,206 bytes.
All file hashes matched after anonymous download, and an independent wheel
installation of the public snapshot reproduced raw, single-view, flip, and
example outputs bit for bit. The suite passed 112 tests. An independent scan
found zero occurrences of the known local identifiers across 264 files/archive
members, and confirmed numeric evidence preservation in all 50 sanitized
research files. **The old public revisions are now unavailable:** all 32
anonymous checks of superseded revision APIs and download URLs returned 404,
including requests with unique cache-bypassing parameters. At that cleanup, the repository had
two clean commits (initial creation and release), using the public `shlummi`
name and a Hugging Face no-reply email. Anonymous loading of the final revision
reproduced the original research embeddings bit for bit, maximum error 0.

Version **0.1.1** removes local machine identifiers from the public model
metadata and research evidence. The packed tensor payload and inference
descriptors remain identical to the fixed measured research checkpoint.
Original artifacts and evidence remain unchanged locally. The public model
file is 38,201,664 bytes, SHA256
`0b78825277f92c864564ac738774473a9ab8a49d5a28c75eb504167e85c4668c`.
It has a new checksum because its metadata changed, with both checksums and
the payload digest recorded in `evaluation.json` and `release.json`.

The source checkpoint is the fixed codes-and-scales refinement
documented in [DISTILLATION.md](DISTILLATION.md), SHA256
`13e24424f36b06c09bc4f0c42c0572fa943bc4cb47ad2073b93f12819d4e28d1`.

The package contains the approximately 38.2 MB packed model, its manifest,
configuration and model card, an installable inference wheel and source,
an aligned-face example, all five numeric benchmark results, and a research
source snapshot. The model card preserves upstream non-commercial research
restrictions, identifies dense exclusions and whole-file storage cost,
and explains inference expansion into ordinary FP32 PyTorch tensors.
The project's original released code is MIT-licensed with upstream notices.

## Build and verify

The **v0.3.0 fast packed CUDA runtime package is published and retained locally**.
The earlier v0.1.1 and v0.2.0 packages are also retained locally. The new wheel
includes both packed CUDA backends, retains compressed model tensors during
inference, and has complete validation on the five frozen benchmarks. Model
payload bytes remain unchanged. See [RUNTIME_FAST.md](RUNTIME_FAST.md) for
the 7.50x/6.70x speed gains, graph memory accounting, and small CPLFW precision
loss. [RUNTIME.md](RUNTIME.md) retains the original tiled backend's results.
The package contains separate `runtime.json` evidence for the fast comparison.

```powershell
python scripts/prepare_hf_release.py --output releases/huggingface/arcface-r100-ternary-v0.3.0 --runtime-evidence results/evidence/packed_runtime_fast_20261001T192433_330a7f63.json
.venv/Scripts/python.exe scripts/verify_hf_release.py releases/huggingface/arcface-r100-ternary-v0.3.0 --packed-cuda --fast-cuda --evidence results/evidence/hf_fast_runtime_release_validation.json
```

The builder requires complete fast runtime evidence, a passed predeclared
accuracy tolerance, and unchanged implementation fingerprints. It copies an
explicit inference dependency closure, checks the frozen
source-model and tensor-payload hashes, sanitizes packed metadata, generates
metrics from retained measured records, and builds a wheel
outside the upload folder, and records every release file hash. Outputs refuse
overwrites. The research snapshot includes allowlisted tracked/new source and
numeric evidence; checkpoint/data/cache files are excluded. Public copies of
evidence replace absolute local paths and hostnames, preserving numeric values
and recording the original and sanitized file hashes. The privacy guard scans
the packed header, source archive, nested wheel metadata, and all public text
for local identifiers and credential patterns. The upload has a 64 MiB maximum
and rejects unexpected files.

The verifier installs the wheel into a separate target, runs isolated Python
outside the repository, confirms imports come from that installation, and
compares raw, single-view and original-plus-flip outputs on four retained
validation faces against the original research reader. It also runs the
published example on two losslessly saved crops. The runtime dependencies are
reused; the inference code installation is independent. These inputs remain
local and are not in the release. This is a packaging check, not a new
verification benchmark or additional tuning.

The v0.3.0 independent installation checks all three backends. Unpacked CPU
outputs must remain bitwise identical to the frozen reader. Both installed CUDA
backends must retain exactly 38,376,236 model tensor bytes without FP32 weight
matrix shadows. Accurate packed embeddings must exceed 0.99999999 cosine and
fast packed embeddings 0.99999 on these diagnostic inputs. The fast check also
requires one cached graph shape. Both CUDA example invocations are checked.
Evidence is in `results/evidence/hf_fast_runtime_release_validation.json`;
the full suite passes 124 tests. The exact public snapshot also passed this
independent installation check; evidence is in
`results/evidence/hf_fast_runtime_public_download_validation.json`.

The local v0.2.0 verification passed for both backends. Unpacked CPU outputs
remain bitwise identical; installed packed CUDA embeddings have minimum cosine
0.9999999999178 on the four validation faces, and the model retains exactly
38,376,236 tensor bytes without FP32 weight matrix shadows. The CUDA example
also passed. Package privacy scanning inspected 296 text/metadata members,
including CUDA source and nested archives. Evidence is in
`results/evidence/hf_runtime_release_validation.json`. The complete suite
passed 121 tests. No v0.2.0 publication has been performed.

## Publish

Use the local Hugging Face login, authenticated as `shlummi`. Keep tokens out of
source files and command arguments. The system Python includes huggingface_hub
and the existing `hf` CLI; the project CUDA environment remains unchanged.

```powershell
# Read-only inventory, account, model-card and destination checks.
python scripts/publish_hf_release.py releases/huggingface/arcface-r100-ternary-v0.3.0 --evidence results/evidence/hf_fast_runtime_publish_preflight.json
# Publish the prepared update when publication is requested.
python scripts/publish_hf_release.py releases/huggingface/arcface-r100-ternary-v0.3.0 --publish --evidence results/evidence/hf_fast_runtime_publication.json
```

The uploader refuses an unrelated existing repository or different model,
uploads only inventoried files, then downloads the exact Hub commit anonymously
and verifies every file hash. Publication evidence is saved in
`results/evidence/hf_publication.json`. Run `verify_hf_release.py` on the recorded
downloaded snapshot to test the actual public copy with the same independent
wheel installation and inference comparison.

After explicit authorization to permanently remove old public revisions,
the first cleanup attempt super-squashed the single `main` branch. That reduced
the visible history to one commit, but anonymous requests by exact old revision
IDs still downloaded the identifying manifest. Squashing visible history alone
did not revoke those URLs.

The final cleanup recreated only `shlummi/arcface-r100-ternary` at the same URL
from the exact verified 26-file clean package. Both the original and current
public packages were fully backed up and hash-verified first. Preflight checked
that there were no likes, recorded downloads, discussions, additional branches,
or tags. The repository was recreated privately, its restored files verified,
then made public and verified again anonymously. The current model bytes,
results, code, and public URL were preserved. The superseded revision APIs and
download URLs now return 404.

Evidence is in `results/evidence/hf_privacy_recreation.json`,
`hf_privacy_history_verification.json`, and
`hf_privacy_recreated_remote_loader_validation.json`. Original local research
artifacts and archived public snapshots remain intact. Previously downloaded
copies or external caches cannot be recalled.

`--purge-history` performs only the first super-squash operation; verify old
revision URLs independently before claiming that identifying files are no
longer available.

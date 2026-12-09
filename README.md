# Ternary ArcFace R100 research

Local, auditable compression research using the **official InsightFace MS1MV2 R100**. The numerical conversion and FP32/BF16 baseline are verified and were committed as `9024fa4` before any quantization code was added. **The predefined good majority-ternary goal is met:** the latest fixed embedding refinement measures 99.7833% LFW, 97.5143% CFP-FP and 97.6167% AgeDB-30 with 80.158% of parameters ternary. The packed file is 38.202 MB, versus 260.989 MB for FP32. Two previously unused benchmarks measure 95.7500% CALFW and 92.0833% CPLFW, versus freshly measured FP32 references of 96.1000% and 92.7833%. See [DISTILLATION.md](DISTILLATION.md) for the refinement and fresh checks, [BLOCKS.md](BLOCKS.md) for the initial good model, [BASELINE.md](BASELINE.md) for the exact checkpoint, [RESULTS.md](RESULTS.md) for every candidate, and [ACTIVATION.md](ACTIVATION.md) for the earlier batch. Excellent accuracy limits remain unmet. The small LFW gain does not establish superiority over FP32; CALFW/CPLFW share LFW identities.

**InsightFace pretrained weights and the associated training-data annotations are for non-commercial research only.** InsightFace's MIT source-code license does not grant commercial rights to pretrained weights. Dataset-specific restrictions also apply. See the [official licensing statement](https://github.com/deepinsight/insightface/blob/1480e705287bc5d59f923b46c260ec6e3e4150f6/README.md#license) and [model zoo](https://github.com/deepinsight/insightface/blob/1480e705287bc5d59f923b46c260ec6e3e4150f6/model_zoo/README.md). No checkpoints, face images, benchmark bins, decoded caches, or embeddings are committed.

## Selected checkpoint

Hugging Face release packaging and independent installation checks are documented
in [HF_RELEASE.md](HF_RELEASE.md). The release is available at
[shlummi/arcface-r100-ternary](https://huggingface.co/shlummi/arcface-r100-ternary).

- Official archive: `model-r100-ii.zip`, linked from InsightFace's R100 / MS1MV2 / ArcFace model-zoo row.
- Original representation: MXNet 1.2-era `model-symbol.json` and `model-0000.params`, inference output `fc1_output`.
- PyTorch representation: official `iresnet100` block topology `[3,13,30,3]`, 65,156,160 parameters, 512 raw output dimensions. The adapter preserves the legacy checkpoint's BN epsilon `2e-5`, dropout `0.4`, fixed final BN gamma, and embedded `(RGB - 127.5) / 128` normalization.
- Inputs are **already aligned 112×112 RGB faces with raw pixel values 0–255**. Do not pre-normalize inputs to this particular adapter. Embeddings are L2-normalized by the evaluation pipeline.
- The modern PyTorch source is vendored unmodified at a fixed official revision; `model/legacy.py` adapts its forward pass. Every original source tensor maps explicitly to one PyTorch state entry. Conversion uses no R50, alternate dataset model or BN folding. Later reconstruction optimizes ternary codes/scales from this checkpoint without training a network from scratch.
- Exact source URLs, source revision, serialization details, and SHA256 locks are in `configs/model.json` and `configs/upstream_sources.json`.

## Native Windows environment

Use Python 3.10. The commands below operate in this repository. The main CUDA environment and the CPU-only legacy reference environment are separate. WSL and cloud GPUs are unnecessary for this stage.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

python -m venv .venv-mxnet
.\.venv-mxnet\Scripts\python.exe -m pip install --no-deps -r requirements-mxnet.txt
.\.venv-mxnet\Scripts\python.exe -m pip install requests==2.32.5 graphviz==0.8.4
```

The last Windows MXNet wheel pins obsolete NumPy and Requests metadata. The reference environment deliberately uses NumPy 1.23.5 and Requests 2.32.5 with `--no-deps` for that wheel; this exception is isolated and recorded in `export.json`. Its ability to load and execute the exact checkpoint is tested. Numerical agreement with the independent original runtime remains mandatory. `pip check` reports those two legacy metadata conflicts in this environment; the main CUDA environment must pass `pip check`.

## Reproduce the baseline

```powershell
.\.venv\Scripts\python.exe scripts/download_model.py
# Fetch only the three evaluation files with bounded HTTP range requests.
.\.venv\Scripts\python.exe scripts/download_benchmarks.py
.\.venv-mxnet\Scripts\python.exe scripts/export_mxnet.py
.\.venv\Scripts\python.exe scripts/convert_mxnet.py
.\.venv-mxnet\Scripts\python.exe scripts/decode_benchmarks.py
.\.venv\Scripts\python.exe scripts/prepare_validation_inputs.py
.\.venv-mxnet\Scripts\python.exe scripts/reference_mxnet.py
.\.venv\Scripts\python.exe scripts/compare_embeddings.py --device cuda
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/benchmark_baseline.py
.\.venv\Scripts\python.exe scripts/report.py
```

Conversion refuses to overwrite an existing artifact. Reuse a successfully converted artifact, or choose a fresh `--output` directory and update the baseline config. Every benchmark gets a new timestamped results directory; failed runs are preserved too. `--check-only` validates inputs without fabricating accuracy. `--precision fp32 --device cpu` enables a slow CPU-only baseline; the default measures FP32 and BF16 autocast on CUDA.

If a download is unavailable, place the exact original files at:

```text
checkpoints/original/model-r100-ii/model-symbol.json
checkpoints/original/model-r100-ii/model-0000.params
data/benchmarks_ms1mv2/lfw.bin
data/benchmarks_ms1mv2/cfp_fp.bin
data/benchmarks_ms1mv2/agedb_30.bin
```

Use `download_model.py --archive PATH_TO_model-r100-ii.zip` for a manual checkpoint archive, or `download_benchmarks.py --local-dir PATH --source-url ORIGINAL_URL` for locally supplied bins. The selected model's hashes must match. Local benchmark imports still need original decoding, protocol inspection, conversion validation, and measured accuracy before the baseline gate can pass. No fallback model is selected automatically.

## Protocol and measurement

Verification uses the InsightFace pair order: LFW 6,000 pairs; CFP-FP 7,000 pairs; AgeDB-30 6,000 pairs. Each has ten contiguous, balanced folds. For each fold, the threshold is selected using only the other nine folds on squared L2 distances between unit embeddings. The threshold grid is `[0,4)` in steps of `0.01`, matching upstream; the same-face comparison is strict `<`. No PCA or evaluation-set calibration is used.

The default test-time augmentation sums the **raw original and horizontally flipped embeddings, then L2-normalizes the sum**, matching the official verification code. The original MXNet JPEG decoder produces immutable uint8 mmap caches so differences in newer JPEG libraries cannot change this baseline's pixels. The encoded bins remain untouched. Conversion validation uses 48 real benchmark images solely to check numerical equivalence, never to optimize a quantizer.

FP32 disables TF32. BF16 means CUDA autocast with FP32 parameter storage; it is not a BF16 serialized model. Forward timing uses resident device inputs, five warmup iterations and twenty synchronized measurements. Batch latency, batch throughput and batch-one latency are distinct. Dataset timing also reports decoding/transfer/output/flip overhead separately. VRAM reports PyTorch's peak allocated/reserved memory, not all processes' GPU memory.

The baseline gate requires complete evaluation on all three datasets, the locked MS1MV2 benchmark hashes, and independently validated conversion. Conservative minimums catch obviously broken accuracy (99% LFW and 97% CFP-FP/AgeDB); these are diagnostics, not claimed performance or quantization success targets. Any failure leaves quantization disabled.

During baseline setup, an older CFP-FP bin in the official CASIA container measured 96.33%, materially below the checkpoint's training log. The MS1MV2 container has a different CFP-FP file while its LFW/AgeDB files are identical. That earlier run is preserved for diagnosis. The matching MS1MV2 file is selected by provenance, with its hash locked in `configs/benchmarks.json`; the evaluation threshold rule and pair labels are unchanged. HTTP byte ranges also avoid Drive rejecting the full 13 GB archive request. Baseline setup fetched evaluation entries only. The separate later calibration stage samples CASIA training records with explicit benchmark-content exclusion.

## Research stages

1. Establish and commit this baseline with complete provenance and measurements.
2. Implement transparent threshold and alternating ternary reconstruction, configurable layer exclusions, per-tensor/per-channel/grouped scales, group sizes 32/64/128/256, and round-trip-tested 2-bit/base-3 storage.
3. Evaluate every meaningful candidate against the exact locally measured FP32 baseline and preserve unsuccessful results.
4. Measure activation-aware reconstruction using separately sourced calibration faces and reserve independent faces for diagnostics. Benchmark images must never be calibration inputs.
5. Compare larger calibration with joint residual-block reconstruction using propagated compressed inputs, then independently replay the packed objectives and reserved-face diagnostics.
6. Compare fixed embedding refinements and measure previously unused CALFW/CPLFW protocols against newly measured exact FP32 references; fresh tests never choose optimizer settings or checkpoints.

Storage compression, inference using unpacked ternary weights, and kernels that accelerate ternary arithmetic will be reported as separate accomplishments. No native ternary speedup is assumed.

## Run a packed ternary experiment

```powershell
.\.venv\Scripts\python.exe scripts/ternarize.py --output checkpoints/my_g128_edges --group-size 128 --scale grouped --method optimized --keep-first-fp16 --keep-last-fp16
.\.venv\Scripts\python.exe scripts/benchmark_ternary.py checkpoints/my_g128_edges --label my_g128_edges
.\.venv\Scripts\python.exe scripts/report.py

# The fixed first batch covers threshold/optimized/alternating, all/first/last/
# edges/stage4 exclusions, four group sizes, and per-channel/per-tensor scales.
.\.venv\Scripts\python.exe scripts/run_experiments.py
# Resume with the actual timestamped matrix directory printed by that command.
.\.venv\Scripts\python.exe scripts/run_experiments.py --resume results/matrix_TIMESTAMP_ID

# Isolate the four residual stages, first convolution and final FC individually.
.\.venv\Scripts\python.exe scripts/run_experiments.py --config configs/sensitivity.json
# Implementation diagnostic; this does not tune quantization on test images.
.\.venv\Scripts\python.exe scripts/diagnose_reconstruction.py checkpoints/my_g128_edges
```

The baseline gate verifies the original conversion, measured baseline and selected benchmark hashes before exporting. Exports refuse to overwrite checkpoints. Each evaluation records three datasets, fold std, drops against local FP32, accuracy retention, embedding cosines, code distributions, actual disk bytes, bits per parameter, load/unpack time, latency, throughput and VRAM. CSV/JSON summaries and full evidence are generated by `report.py`; individual runs retain their settings, environment and folds.

The initial 12-candidate batch was run from the baseline commit with new quantization code in the working tree. Its final implementation and evidence are committed in the next research stage; `results/evidence/experiment_implementation.json` identifies the core source hashes and this provenance limit. Later exports also embed exact source-file hashes and the dirty-working-tree flag in provenance. Dataset/weight/packed-file hashes remain locked independently of Git status.

`scripts/plot_results.py` renders the measured storage-versus-loss figure with matplotlib. It can run in a separate plotting environment (this machine's system Python has matplotlib 3.8.4), since it does not load models or change benchmarks. Install `matplotlib==3.8.4` in the plotting environment if needed, then run it after `report.py`. The exported PNG/SVG in `docs/figures/` use actual whole-file bits and measured losses; no missing results are filled in.

`--scale grouped` uses contiguous input groups within each output channel. `--scale per-channel` uses one scale for each output channel and ignores group size; `--scale per-tensor` uses one scale for the entire weight tensor. `--method threshold` searches a threshold grid, `optimized` solves each group's unweighted support/scale problem, and `alternating` records iterative assignment/scale improvements. Read the derivation in [docs/QUANTIZATION.md](docs/QUANTIZATION.md).

`--keep-stages 1 3`, repeatable `--exclude REGEX`, and `--min-elements` configure inclusion. Untouched floating tensors are stored in FP16, including BatchNorm parameters/running statistics, PReLU, biases and excluded FC/Conv weights. Their substantial storage cost is reported. `--packing base3` packs five ternary digits per byte; `--packing 2bit` is a tested debugging alternative. Neither method saves a float shadow copy in the artifact.

The default inference backend unpacks weights to FP32 and uses ordinary PyTorch kernels. The optional **`backend="packed-cuda"`** keeps ternary weights in base-3 bytes with FP16 scales and excluded convolution/FC weights in FP16 throughout inference. It decodes bounded tiles in CUDA shared memory and saves GPU memory, with slower forward execution. See [RUNTIME.md](RUNTIME.md) for that backend's complete five-benchmark validation. The newer **`backend="packed-cuda-fast"`** temporarily decodes one FP16 layer, uses cuDNN/cuBLAS and CUDA graphs, and measures **2.54 ms per face and 13.65 ms per batch of 32**, 7.50x/6.70x faster than the tiled backend. Resident model tensors remain 38.38 MB; four benchmark means match and CPLFW loses 0.0667 percentage points. See [RUNTIME_FAST.md](RUNTIME_FAST.md) for full GPU memory accounting, precision evidence, requirements, and the published v0.3.0 package. Whole-file bits per parameter include dense exclusions and metadata; code-plus-scale bits per ternary weight are a separate figure.

## Real separate calibration

The fixed strategy-C batch uses 128 separately sourced aligned CASIA training faces and 64 diagnostic faces, with distinct CASIA labels across the split. The public source is the [official InsightFace CASIA bundle](https://github.com/deepinsight/insightface/blob/1480e705287bc5d59f923b46c260ec6e3e4150f6/recognition/_datasets_/README.md). A seeded candidate draw spans the full training index; benchmark bins never supply calibration faces. See [ACTIVATION.md](ACTIVATION.md) for exact settings, hashes, measured comparisons, heldout checks and limitations.

```powershell
.\.venv\Scripts\python.exe scripts/download_calibration.py
.\.venv-mxnet\Scripts\python.exe scripts/validate_calibration_records.py
.\.venv\Scripts\python.exe scripts/calibrate.py data/casia_calibration_128_64/train --provenance data/casia_calibration_128_64/train_source.json --output data/casia_activations_train128_s256 --max-images 128 --samples-per-layer 256 --batch-size 8
.\.venv\Scripts\python.exe scripts/calibrate.py data/casia_calibration_128_64/heldout --provenance data/casia_calibration_128_64/heldout_source.json --output data/casia_activations_heldout64_s256 --max-images 64 --samples-per-layer 256 --batch-size 8
.\.venv\Scripts\python.exe scripts/run_experiments.py --config configs/experiments_activation.json
# Use the new matrix directory printed by the preceding command.
.\.venv\Scripts\python.exe scripts/diagnose_activation.py --matrix results/matrix_TIMESTAMP_ID
.\.venv\Scripts\python.exe scripts/report.py
.\.venv\Scripts\python.exe scripts/report_activation.py
```

The downloader verifies the complete training member's ZIP CRC and SHA256, retaining only selected faces plus a local cache of individually hashed 8 MiB compressed ranges. Exact bounded responses, size/time limits, atomic cache writes and retries make a failed transfer resumable. The first interrupted attempt is retained. Large caches and all source faces are ignored by Git. Existing verified source selections can be reused; activation captures and model exports refuse to overwrite previous artifacts.

For another independently sourced set, complete `configs/calibration_source.example.json` with source, split, license, alignment and explicit benchmark-image/pair exclusion declarations. The example deliberately fails until completed.

```powershell
.\.venv\Scripts\python.exe scripts/calibrate.py data/my_separate_faces --provenance configs/my_calibration_source.json --output data/my_calibration --max-images 64 --samples-per-layer 256
.\.venv\Scripts\python.exe scripts/ternarize.py --output checkpoints/my_activation_g128 --method activation-aware --calibration data/my_calibration --group-size 128 --keep-first-fp16 --keep-last-fp16
.\.venv\Scripts\python.exe scripts/benchmark_ternary.py checkpoints/my_activation_g128 --label my_activation_g128
.\.venv\Scripts\python.exe scripts/report.py
```

Calibration rejects benchmark source directories and matching encoded-file or decoded-pixel hashes across all locally retained benchmark versions. These checks cannot prove that benchmark identities or transformed images are absent. The capture uses exact FP32 teacher inputs, stores sampled patches/FC inputs in FP16, and reads them one layer at a time for reconstruction. It never changes the evaluation protocol or uses evaluation accuracy to choose codes/scales. The first measured batch uses 128 faces, batch 8, 256 convolution inputs/layer and four reconstruction iterations; the generic capture default remains 64 faces. The bounded continuation raises the hard caps to 4,096 faces, batch 16 and 4,096 samples/layer. Synthetic fixtures check mechanics, while full locked face benchmarks measure actual quality. Reserved diagnostic faces never tune settings.

## Joint residual-block reconstruction

The fixed continuation first increases calibration to 1,024 CASIA training faces and 2,048 convolution patches per layer, then jointly refines all convolution codes/scales in each of the 49 residual blocks. Each block sees inputs propagated through the already compressed prefix and targets the original FP32 teacher's output. First convolution, final FC, BN, PReLU and other dense tensors retain their original FP16 representation. No identity labels, benchmark accuracy or reserved-face results enter the optimizer. See [BLOCKS.md](BLOCKS.md) and [the derivation](docs/QUANTIZATION.md).

```powershell
# Reuse the verified CASIA range cache; omit --offline for a fresh public download.
# The earlier 128/64 selection must exist so its reserved identities can be excluded.
.\.venv\Scripts\python.exe scripts/download_calibration.py --offline --train-faces 1024 --heldout-faces 128 --seed 20261001 --output data/casia_calibration_1024_128 --exclude-heldout data/casia_calibration_128_64/manifest.json
.\.venv-mxnet\Scripts\python.exe scripts/validate_calibration_records.py --source data/casia_calibration_1024_128
.\.venv\Scripts\python.exe scripts/calibrate.py data/casia_calibration_1024_128/train --provenance data/casia_calibration_1024_128/train_source.json --output data/casia_activations_train1024_s2048 --max-images 1024 --samples-per-layer 2048 --batch-size 8 --seed 20261001
.\.venv\Scripts\python.exe scripts/run_experiments.py --config configs/experiments_blocks.json
# Substitute the newly printed matrix directory.
.\.venv\Scripts\python.exe scripts/diagnose_blocks.py --matrix results/matrix_TIMESTAMP_ID
.\.venv\Scripts\python.exe scripts/report.py
.\.venv\Scripts\python.exe scripts/report_blocks.py
python scripts/plot_results.py
```

The earlier 64 reserved identities are excluded from the larger selection; 128 new faces are also reserved. All 192 diagnostic faces stay outside fitting and checkpoint selection. The block optimizer uses 300 Adam steps, batch 8, learning rate 0.005 and true hard-forward error checks on a fixed 64-face calibration subset every 50 steps. Only the best actual ternary/FP16-scale block state is exported. Full traces, the failed zero-scale initialization attempt, source hashes and independent replay checks are preserved. Increasing calibration alone was measured separately and remained below the good target.

## Embedding refinement and fresh benchmarks

The next fixed batch compares scale-only and code-plus-scale teacher-guided refinements of the retained block model. Both preserve dense exclusions and the original 80.158% ternary coverage. They run 600 Adam steps with batch 8, learning rate 0.0003 and teacher targets from the separate CASIA source only. A 64-face calibration selection split is excluded from distillation minibatches, leaving 960 fit faces; it was used in earlier block fitting and is not an independent holdout. The 192 diagnostic faces remain untouched by fitting/selection.

CALFW and CPLFW are fetched as two bounded archive members, locked by CRC/SHA256 and decoded with original MXNet. Each contains 6,000 pairs and balanced ten-fold protocols. They were unused in this project, but are LFW-derived and share its identities. Exact encoded/pixel overlap with all retained calibration and diagnostic faces is zero. Each fresh FP32 reference is measured from the original model. See [DISTILLATION.md](DISTILLATION.md) for all five benchmark comparisons, settings, limitations, resource measurements and reproduction commands.

```powershell
.\.venv\Scripts\python.exe scripts/download_fresh_benchmarks.py
.\.venv-mxnet\Scripts\python.exe scripts/decode_benchmarks.py --benchmarks data/benchmarks_casia_fresh --datasets calfw cplfw
.\.venv\Scripts\python.exe scripts/benchmark_fresh.py --checkpoints checkpoints/matrix_20261001T021605_7201b6a8_block_g64_train1024 --labels block_g64_train1024
.\.venv\Scripts\python.exe scripts/distill_ternary.py --label distill_scale_g64 --output checkpoints/my_scale_refinement
.\.venv\Scripts\python.exe scripts/distill_ternary.py --label distill_codes_g64 --output checkpoints/my_codes_refinement
```

Complete both original and fresh evaluations plus independent diagnostics using the commands in the report. The two refinements were declared before the first fresh score was measured. No additional candidate was introduced after inspecting their benchmark results. The code-plus-scale candidate changes 5,783 of 52,228,096 ternary codes; most improvement in this fixed batch comes from scale refinement. It improves the original CFP-FP score and fresh CPLFW, while CALFW loses two pairs relative to the retained block model. All results remain reported.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

Tests cover ternary assignments/scales, exhaustive small support search, alternating-error traces, all 243 base-3 bytes, both packing formats and partial groups, corrupted checkpoints, exact reconstruction/model replacement, calibration separation/capture/loading, RecordIO framing, resumable source integrity, embedding normalization/cosines, protocol folds, parameter counts and actual bits calculations. Block tests check exact hard forward weights, finite surrogate gradients, valid zero-scale recovery, reconstruction with changed inputs, frozen dense tensors and packed round trips. Distillation tests check feature-loss gradients/magnitude, unchanged codes in scale-only fitting, frozen dense state and fit/selection separation. Fresh benchmark tests enforce strict integer 0/1 targets, reject arbitrary truthy values and verify original-decoder caches. All 89 tests passed for the fresh/refinement continuation. Synthetic fixtures are labeled and do not substitute for measured face benchmarks.

## Layout

`configs/` holds locked inputs and settings; `scripts/` provides direct commands; `src/ternary_arcface/` contains the model, data and evaluation implementation; `tests/` checks protocol, provenance and tensor preservation. `checkpoints/`, `data/` and per-run `results/` are ignored. Small reproducibility/diagnostic records in `results/evidence/` are tracked; full CSV/JSON/embedding results remain local. `docs/upstream/` preserves the pinned first-party reference sources and their original notices.

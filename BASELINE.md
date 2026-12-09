# Exact-checkpoint R100 baseline

Status: **verified**. Quantization gate: **passed**.

## Checkpoint and implementation

Selected model: `insightface-ms1mv2-r100-mxnet-model-r100-ii`. Backbone: R100; training dataset stated by InsightFace: MS1MV2. Original serialization: MXNet symbol JSON and NDArray parameters.

[First-party model source](https://drive.google.com/file/d/1Hc5zUfBATaXUgcU2haUNa7dcaZSw95h2/view); [pinned official model zoo](https://github.com/deepinsight/insightface/blob/1480e705287bc5d59f923b46c260ec6e3e4150f6/model_zoo/README.md). Source revision: `1480e705287bc5d59f923b46c260ec6e3e4150f6`.

InsightFace pretrained weights are for **non-commercial research only**. Source-code MIT licensing does not grant commercial weight rights.

| Artifact | SHA256 |
| --- | --- |
| Original archive | `eab0e5bcca81c070f56ffb11a1c32d7b2e574a8bb94f32590e7b48b355c13d1f` |
| Original model-0000.params | `931257c0b7174254fd81314706f2591cc6d1dd7299275bb8cf01c774ed0da8be` |
| Original model-symbol.json | `5074cee9924f56566f5735ef2bcf5dd50e72ef53938c50af328d5b0c7df3d80c` |
| Converted model.safetensors | `3501ef740220db4e5ddaf965dae93e5e31202627ca89a15fc9b7071f8ed22a2b` |

Parameters: **65,156,160** (including fixed final BN gamma); output dimension: **512**. Converted FP32 weight file: **260,988,528 bytes**. This contains float weights plus BN buffers and serialization metadata; it is not a compressed model.

The official PyTorch iresnet100 topology is `[3,13,30,3]`. The legacy adapter preserves eps=2e-5 and `(RGB-127.5)/128` inside forward. It takes aligned 112x112 RGB pixels in [0,255]. All 771 original arrays are explicitly mapped, without BN folding. The final BN gamma remains fixed. Decoder caches preserve original MXNet pixels.

## Numerical validation

Passed: **True**; real aligned images compared: **48**.
Minimum embedding cosine: **0.999999999995**; mean cosine: **0.999999999998**; maximum relative raw-output L2 error: **0.000003190**.

Acceptance requires minimum cosine >=0.99999 and maximum relative L2 error <=0.001, comparing the original saved MXNet graph on CPU against converted PyTorch FP32. Validation images are used only for conversion checks, never quantizer calibration.

## Locally measured verification

Accuracy and std are percent; std is population std across ten fixed folds. Raw original+flip embeddings are summed before normalization. Each fold's threshold is chosen only on its nine training folds. No PCA.

| Dataset | Precision | Accuracy % | Fold std % | Parameters | Weight file bytes | Embedding dim |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| lfw | fp32 | 99.7667 | 0.2809 | 65,156,160 | 260,988,528 | 512 |
| cfp_fp | fp32 | 98.2286 | 0.5721 | 65,156,160 | 260,988,528 | 512 |
| agedb_30 | fp32 | 98.2333 | 0.7157 | 65,156,160 | 260,988,528 | 512 |
| lfw | bf16 | 99.7667 | 0.2809 | 65,156,160 | 260,988,528 | 512 |
| cfp_fp | bf16 | 98.2571 | 0.5451 | 65,156,160 | 260,988,528 | 512 |
| agedb_30 | bf16 | 98.2333 | 0.7157 | 65,156,160 | 260,988,528 | 512 |

| Precision | Batch | Images/sec | Batch latency ms | Single latency ms | Peak eval VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp32 | 32 | 1180.37 | 27.110 | 10.316 | 630.72 |
| bf16 | 32 | 1781.63 | 17.961 | 9.256 | 662.28 |

Timing is synchronized, forward-only on resident real input images, without decoding, transfers, or flip augmentation. Batch-one latency is measured separately. FP32 uses TF32 disabled. BF16 uses autocast with FP32 weights; its serialized size is therefore the same. VRAM is PyTorch allocated memory, including the model, rather than whole-machine GPU usage.

## Benchmark provenance

Evaluation bins come from the official InsightFace **ms1mv2 container**, [source archive](https://drive.google.com/file/d/1SXS4-Am3bsKSK615qbYdbA_FMVh3sAvR/view). This container supplies evaluation data only; the checkpoint is still the selected **MS1MV2 R100**.

| Dataset file | Pair count | SHA256 |
| --- | ---: | --- |
| lfw.bin | 6000 | `9b711dca71a47fc9f295a28514abe8cc4e457632a8d634264691398c99569593` |
| cfp_fp.bin | 7000 | `d47cdcfe71efe12ff34438fa2254472f144eaa6f22f8ae7e210410c885fa2e43` |
| agedb_30.bin | 6000 | `1af672c0ea829b95951b12628687956fe54263614b60b0ec5af9cdfdc4480b30` |

Downloaded archive byte ranges: 194151435; full container size: 13247758075 bytes. ZIP CRC and extracted-file SHA256 are checked. The entire training archive's SHA256 is unavailable because it was not downloaded; no training images were extracted.

A full MS1MV2 archive request initially returned a Drive quota error. Standard bounded HTTP range requests retrieved only its evaluation entries. An earlier attempt using the official CASIA container exposed a different CFP-FP image version: 96.3286% FP32 accuracy. Its LFW and AgeDB bins have the same hashes as MS1MV2. CFP-FP labels match, but all 200 sampled decoded images differ; channel reversal does not explain the pixel differences. The older run remains recorded and is excluded from the quantization gate. The matching MS1MV2 bins are selected and locked by provenance; the model and protocol were unchanged.

## Reproducibility and blockers

Run: `baseline_20260930T230715_969beac9`. Complete environment, random seed, dependencies, GPU/CUDA versions, settings, folds, dataset hashes and timing are recorded in each run's metrics.json and the small results/evidence records.

Core baseline blockers: none.

Published LFW/CFP-FP/AgeDB/MegaFace reference numbers remain in configs/model.json and were not substituted for measurements. MegaFace and IJB-C have not been evaluated. Activation-aware runs use separately sourced training faces; see ACTIVATION.md for the recorded calibration split and exclusion checks.

Run the commands in README.md to reproduce. No source benchmark data, checkpoints or embedding arrays are committed.

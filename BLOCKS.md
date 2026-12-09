# Larger calibration and joint R100 block reconstruction

**Combined majority-ternary goal: met. Accuracy target: good.** This fixed continuation starts from the exact committed official MS1MV2 R100. The baseline, benchmark pixels, pairs, ten folds, threshold grid and raw original+flip normalization are unchanged. No evaluation images or accuracy scores enter reconstruction or checkpoint selection.

## Measured verification

Accuracy is percent, with population standard deviation across the ten fixed folds. The larger-calibration control and block candidate share group-64 scales, base-3 packing, first/final weight exclusions and the same 1,024 calibration faces.

| Model | LFW % | CFP-FP % | AgeDB-30 % | Ternary parameters % | Model MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact FP32 baseline | 99.7667 ± 0.2809 | 98.2286 ± 0.5721 | 98.2333 ± 0.7157 | 0 | 260.989 |
| Earlier 128-face layer reconstruction | 98.9167 ± 0.3962 | 86.0571 ± 1.9359 | 90.3833 ± 1.8620 | 80.158 | 38.200 |
| 1,024-face layer reconstruction | 99.1000 ± 0.4667 | 88.6286 ± 1.7121 | 92.1333 ± 1.5755 | 80.158 | 38.200 |
| 1,024-face joint block reconstruction | 99.7500 ± 0.2814 | 97.2429 ± 0.8477 | 97.5667 ± 0.9345 | 80.158 | 38.201 |

Block-candidate losses against exact FP32: **0.0167 pp LFW, 0.9857 pp CFP-FP, 0.6667 pp AgeDB-30**. Good limits are 0.5/1/1 points; excellent limits are 0.25/0.5/0.5 points. The excellent target is not met. The CFP-FP good-limit margin is 0.0143 points, only one pair out of 7,000. Passing the predefined point-estimate gate does not establish statistical equivalence or performance on new datasets.

Increasing calibration alone improves the earlier model but remains below the good limits. Jointly fitting each residual block with inputs from the compressed prefix produces the larger improvement. These two fixed comparisons do not establish an optimum sample count or a universal layer ranking.

## Fixed data and settings

The [official CASIA training bundle](https://drive.google.com/file/d/1KxNCrXzln0lal3N4JiYl9cFOIhT78y1l/view) supplies only `train.idx` and `train.rec`; the [pinned InsightFace dataset list](https://github.com/deepinsight/insightface/blob/1480e705287bc5d59f923b46c260ec6e3e4150f6/recognition/_datasets_/README.md) records its provenance. A seeded draw spans 490,623 training-image records, with a 3,456-record candidate pool. Deterministic identity/content filtering selects 1,024 training faces and 128 new diagnostic faces from 1,152 distinct CASIA labels. Seed: 20261001.

The earlier 64 reserved CASIA labels and their content are excluded from the entire new selection. All 192 diagnostic faces are absent from fitting and block-state selection. Encoded-file and decoded-RGB hashes are checked against every retained LFW, CFP and AgeDB version. These checks exclude identical content; benchmark-identity and transformed-image disjointness are not proven. Labels are used only for split separation, never as a training loss.

The source expansion used only previously verified cached ranges, fetching 0 new network bytes. The complete training member passed CRC `237cb604` and SHA256 `55006b18e9ed4b28e11ecbe23dc8bdf6b463b47cf07abf22d2f2e291742e143d`. Index SHA256: `ff504de074012d93ee0a08f660dba209aacf5f8c379b7c097f85917dc2e524f9`. Eight saved records independently matched original MXNet headers/JPEG bytes. Calibration uses the declared OpenCV RGB decoder; benchmark pixels remain the locked original-MXNet caches.

Layer reconstruction captures 2,048 convolution input patches (two per calibration face) and 1,024 FC inputs, then runs the existing four-iteration true-output-error method. Its packed output initializes the block candidate. The two-candidate configuration was fixed before this continuation's verification; settings and its exact config hash are preserved in `configs/experiments_blocks.json` and `results/evidence/block_matrix.json`.

The block optimizer processes all 49 residual blocks sequentially. Within a block, it jointly adjusts conv1, conv2 and any projection codes/scales. The target is the original FP32 teacher block on original teacher features; the input is the already compressed prefix's actual features. Features remain FP32 in CPU caches, and only minibatches go to CUDA. Fixed settings: 300 Adam steps per block, batch 8, learning rate 0.005, error audit every 50 steps, and seed 20261001 plus a fixed block index offset.

Forward weights are always hard `scale_FP16 × {-1,0,+1}`. Straight-through derivatives propose code/scale updates; per-face teacher-energy-normalized MSE supplies gradients. Actual hard-output MSE on a fixed 64-face calibration subset selects the best state, including the initial state. Audit proposals can worsen; the retained best-error trace cannot. That subset is part of calibration, with no independent-validation claim. BN, PReLU, biases and all other dense tensors stay frozen at their initial FP16 representation. No network is trained from scratch, and no identity classifier or full-network distillation is introduced.

[BRECQ](https://arxiv.org/abs/2102.05426) motivates fitting blocks together. This is a custom symmetric-ternary MSE adaptation, without BRECQ's full Fisher-weighted objective or its original quantizer; no reproduction of that paper's reported accuracy is claimed. See [the explicit derivation](docs/QUANTIZATION.md).

## Independent checks and reserved faces

The packed export reproduced all 102 optimized hard ternary weight tensors bit for bit. A separate read-only run independently replayed all 49 saved initial/final block objectives through the final packed prefix. Every selected error trace was non-increasing. Preserved dense tensors matched the initialization artifact bit for bit. Neither replay nor the reserved-face checks changed parameters.

Reserved embeddings use the same raw original+flip sum and normalization as verification. They measure transfer to faces outside calibration, without pair thresholds or additional verification-accuracy claims.

| Reserved split | Faces | Mean cosine vs FP32, larger layer calibration | Mean cosine vs FP32, joint blocks | Minimum cosine, joint blocks |
| --- | ---: | ---: | ---: | ---: |
| Earlier reserved faces | 64 | 0.654395 | 0.947063 | 0.806668 |
| New reserved faces | 128 | 0.675239 | 0.950999 | 0.828564 |
| All reserved faces | 192 | 0.668291 | 0.949687 | 0.806668 |

## Real storage and measured resources

**52,228,096 of 65,156,160 parameters (80.158%) are ternary.** Their actual codes plus FP16 scales cost 1.8500 bits/weight. The complete file averages 4.6904 bits/parameter because it includes the dense first convolution/final FC, other floating tensors, integer buffers and metadata. The <=2-bit claim applies to the ternary portion, not the whole model.

| Stored component | Bytes |
| --- | ---: |
| Base-3 codes | 10,445,660 |
| FP16 scales | 1,632,128 |
| Dense untouched tensors and integer buffers | 25,996,624 |
| Header/metadata | 126,599 |
| Total model.tarc | 38,201,011 |
| Complete artifact directory including manifest | 38,273,345 |

The model file is 6.832× smaller than the actual FP32 file. It contains no float shadow copy or optimizer latents. SHA256: `c804e4841b9a2348a86210b0fd15428a9eda53ed5ed0e4329d0590effb2e6d63`.

Successful joint reconstruction and export took 85.52 seconds, peaking at 346.62 MiB of PyTorch allocated VRAM. The largest tracked simultaneous CPU feature caches total 6.891 GiB; that is feature-cache storage, not total process RAM. The 1,024-face teacher-input capture peaked at 557.03 MiB of allocated VRAM.

Inference unpacks into ordinary FP32 PyTorch tensors. The measured forward-only batch-32 throughput is 944.08 images/s, batch latency 33.896 ms and batch-one latency 13.218 ms. Evaluation peak allocated VRAM is 630.72 MiB; load/unpack/transfer took 1.104 seconds. These are ordinary-kernel observations, without a claimed native ternary speedup or compressed inference VRAM. Full protocol/timing caveats and all failed candidates remain in [RESULTS.md](RESULTS.md).

## Preserved failure and reproduction

The first block attempt stopped before optimizing any block because it rejected valid zero FP16 scales in the initialization. The implementation now preserves exact zero initialization and permits learning a nonnegative scale; a focused test verifies both behaviors. No candidate settings changed for the retry. The failed evidence record and matrix entry remain retained alongside the successful run.

Run the [README commands](README.md#joint-residual-block-reconstruction) from the native Windows repository. Source/activation/model exports refuse to overwrite existing artifacts. Matrix resume requires its exact original configuration. The offline source mode requires the complete verified range cache; omit it to fetch missing public ranges. Use fresh output names and a matching configuration for a new capture. Checkpoints, faces and caches remain local and ignored by Git.

Successful reconstruction evidence: `results/evidence/block_reconstruction_20261001T022617_ae4f83ce.json`. Independent replay/heldout evidence: `results/evidence/block_diagnostics_20261001T023249_89dffeee.json`. Full locked LFW/CFP-FP/AgeDB evaluation: `results/evidence/ternary_block_g64_train1024_20261001T022803_c7db0603.json`.

# Fixed embedding refinement and two fresh benchmarks

Two bounded teacher-guided refinements were declared before the first CALFW/CPLFW evaluation. They both initialize the retained good block model, preserve 80.158% ternary coverage and group-64/base-3 packing, and fit only separate CASIA calibration faces. Every candidate and fresh result is reported; fresh accuracy never selects parameters, settings or checkpoints.

## Measured comparison

Accuracy is percent, with population std across ten fixed folds. All five tests use the original MXNet RGB decoder, raw original+flip embedding sum followed by float64 normalization, squared-unit-L2 threshold grid [0,4) step 0.01, strict <, and thresholds chosen only on the other nine folds.

| Benchmark | Exact FP32 | Retained block model | Scale-only refinement | Codes + scales refinement |
| --- | ---: | ---: | ---: | ---: |
| lfw | 99.7667 ± 0.2809 | 99.7500 ± 0.2814 | 99.7833 ± 0.2693 | 99.7833 ± 0.2693 |
| cfp_fp | 98.2286 ± 0.5721 | 97.2429 ± 0.8477 | 97.5143 ± 0.8111 | 97.5143 ± 0.8111 |
| agedb_30 | 98.2333 ± 0.7157 | 97.5667 ± 0.9345 | 97.5667 ± 1.0088 | 97.6167 ± 0.9748 |
| calfw | 96.1000 ± 1.0960 | 95.7833 ± 1.0981 | 95.7333 ± 1.1576 | 95.7500 ± 1.1625 |
| cplfw | 92.7833 ± 1.4511 | 91.9333 ± 1.1576 | 92.0167 ± 1.1606 | 92.0833 ± 1.1932 |

The excellent/good gates apply to the original three benchmarks against their immutable measured FP32 reference. Good losses are <=0.5/1/1 percentage points; excellent losses are <=0.25/0.5/0.5. A tiny LFW point-estimate increase does not establish superiority over FP32.

| Candidate | Original-three accuracy target | CALFW loss vs FP32, pp | CPLFW loss vs FP32, pp |
| --- | --- | ---: | ---: |
| block_g64_train1024 | good | 0.3167 | 0.8500 |
| distill_scale_g64 | good | 0.3667 | 0.7667 |
| distill_codes_g64 | good | 0.3500 | 0.7000 |

## What is fresh, and what is fixed

CALFW tests cross-age verification; CPLFW tests cross-pose verification. Neither benchmark protocol was previously evaluated in this project. Both are LFW-derived and share identities with LFW, so this is a new benchmark check rather than proof on entirely new people. Their first FP32 references were measured locally from the exact original R100, not copied from published model numbers.

The bins come from the [official InsightFace CASIA bundle](https://drive.google.com/file/d/1KxNCrXzln0lal3N4JiYl9cFOIhT78y1l/view), identified by the [pinned dataset list](https://github.com/deepinsight/insightface/blob/1480e705287bc5d59f923b46c260ec6e3e4150f6/recognition/_datasets_/README.md). [The CALFW paper](https://arxiv.org/abs/1708.08197) describes its age-gap pairs and construction. Only the two relevant archive members were fetched with bounded ranges and verified ZIP CRCs. Their observed SHA256s and original-decoder cache hashes are locked in `results/evidence/fresh_benchmark_lock.json` before evaluation. Publisher file checksums are unavailable.

Each file has 12,000 ordered images and 6,000 pairs, with 3,000 positive and 3,000 negative integer 0/1 targets. Every contiguous 600-pair fold contains exactly 300 positives. The preflight initially rejected integer labels; after inspecting these official files, the loader explicitly accepts strict binary integers for CALFW/CPLFW. Arbitrary truthy values remain rejected, and the original three datasets retain their boolean-target contract. No pixels, targets, pair order or threshold rule were changed.

Across both fresh benchmarks, encoded-image and decoded-pixel overlap with all retained calibration and diagnostic source faces is zero. Both OpenCV and original-MXNet decoded pixels are checked. These content checks do not prove absence of transformed copies or training identities. The existing large CASIA range cache was reused; no training records from the fresh evaluation members enter fitting.

## Fixed refinement

Both candidates use the same 1,024 calibration faces and 600 Adam steps, batch 8, learning rate 0.0003, audits every 50 steps, seed 20261001 and random horizontal flips. Original FP32 teacher outputs for both orientations are cached. The loss is mean (1 - embedding cosine) plus 0.1 times raw-output squared error divided by teacher-output squared norm. No identity classifier, pair labels or evaluation embeddings enter the loss.

The scale-only candidate freezes every ternary code. The other candidate permits straight-through code changes as well as scale updates. Every forward uses actual hard {-1,0,+1} codes and FP16-rounded nonnegative scales. BN, PReLU, biases, the first convolution and final FC remain frozen at their initial dense representation. Neither artifact contains optimizer latents or float shadow weights.

A fixed 64-face calibration subset is excluded from these distillation minibatches, leaving 960 fit faces. Its original+flip mean cosine selects the best actual hard state, including the initial state. These 64 faces were used in earlier block fitting, so they are not an independent holdout. The separate 192 diagnostic faces and all benchmark data stay outside fitting and checkpoint selection. Raw proposals can worsen; the retained best-score trace is non-increasing.

[Face feature-distillation research](https://openaccess.thecvf.com/content/CVPR2023/html/Li_Rethinking_Feature-Based_Knowledge_Distillation_for_Face_Recognition_CVPR_2023_paper.html) motivates matching teacher features. This is a small direct angular/raw-MSE experiment, not that paper's reverse-distillation/proxy method or a reproduction of its reported results.

## Packed replay and reserved-face checks

| Candidate | Calibration mean cosine before | Calibration mean cosine after | Reserved 192-face mean cosine before | Reserved mean cosine after | Changed ternary codes |
| --- | ---: | ---: | ---: | ---: | ---: |
| distill_scale_g64 | 0.964537 | 0.969539 | 0.949687 | 0.957133 | 0 |
| distill_codes_g64 | 0.964537 | 0.969557 | 0.949687 | 0.957177 | 5,783 |

Both exports passed bitwise checks for all 102 ternary tensors and all preserved dense tensors. An independent read-only run reproduced each packed calibration selection cosine and compared the 192 reserved faces without changing any weights. Reserved cosine is an embedding diagnostic, not an additional pair-accuracy benchmark.

## Actual storage and resources

| Candidate | Model bytes | Ternary params % | Codes + scales bits/ternary weight | Whole-file bits/parameter | Refinement/export seconds | Peak allocated VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| distill_scale_g64 | 38,202,043 | 80.158 | 1.8500 | 4.6905 | 74.73 | 1750.02 |
| distill_codes_g64 | 38,202,144 | 80.158 | 1.8500 | 4.6905 | 82.23 | 2162.26 |

The <=2-bit figure applies to ternary codes plus scales. The whole file includes dense exclusions, other tensors and metadata. Inference still unpacks to ordinary FP32 PyTorch kernels, with no native ternary speedup claim. Full original-benchmark timing, storage decomposition, code distributions and unsuccessful candidates remain in [RESULTS.md](RESULTS.md).

## Reproduce

```powershell
.\.venv\Scripts\python.exe scripts/download_fresh_benchmarks.py
.\.venv-mxnet\Scripts\python.exe scripts/decode_benchmarks.py --benchmarks data/benchmarks_casia_fresh --datasets calfw cplfw
.\.venv\Scripts\python.exe scripts/benchmark_fresh.py --checkpoints checkpoints/matrix_20261001T021605_7201b6a8_block_g64_train1024 --labels block_g64_train1024
.\.venv\Scripts\python.exe scripts/distill_ternary.py --label distill_scale_g64 --output checkpoints/my_scale_refinement
.\.venv\Scripts\python.exe scripts/distill_ternary.py --label distill_codes_g64 --output checkpoints/my_codes_refinement
.\.venv\Scripts\python.exe scripts/benchmark_ternary.py checkpoints/my_scale_refinement --label distill_scale_g64
.\.venv\Scripts\python.exe scripts/benchmark_ternary.py checkpoints/my_codes_refinement --label distill_codes_g64
# Substitute the newly printed fresh FP32/current-model reference run.
.\.venv\Scripts\python.exe scripts/benchmark_fresh.py --checkpoints checkpoints/my_scale_refinement checkpoints/my_codes_refinement --labels distill_scale_g64 distill_codes_g64 --reference-run results/fresh_benchmark_TIMESTAMP_ID
.\.venv\Scripts\python.exe scripts/diagnose_distillation.py --checkpoints checkpoints/my_scale_refinement checkpoints/my_codes_refinement
.\.venv\Scripts\python.exe scripts/report.py
.\.venv\Scripts\python.exe scripts/report_distillation.py
```

Use [BLOCKS.md](BLOCKS.md) to reproduce the initialization; update its declared path/hash only before starting a new fixed refinement batch. Existing packed outputs refuse overwrites. All large face data, activation caches, embeddings and model artifacts stay local and ignored by Git. Tracked evidence contains provenance, numeric metrics, folds, implementation hashes and the failed initial download/preflight records.

Independent diagnostics: `results/evidence/distillation_diagnostics_20261001T035849_eeb2b1f3.json`. Fixed settings: `configs/experiments_distill.json`. All 89 tests passed for this continuation.

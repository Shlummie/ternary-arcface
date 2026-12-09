# Real activation-aware R100 reconstruction

The fixed strategy-C batch compares true layer-output reconstruction with the matching weight-only packed models. All candidates use the exact committed MS1MV2 R100, locked evaluation pixels, original+flip rule, ten folds and threshold protocol. No benchmark images or accuracy scores choose reconstruction codes, scales, iterations or candidate settings.

## Verification results

The locally measured FP32 reference is 99.7667% LFW, 98.2286% CFP-FP and 98.2333% AgeDB-30. Table entries show weight-only → activation-aware accuracy; gains are absolute percentage points.

| Fixed candidate | LFW % | CFP-FP % | AgeDB-30 % | Ternary parameters % | Model MB | Codes + scales bits/ternary weight | Whole file bits/parameter | Accuracy target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| activation_g128_edges | 72.5333 → 97.6500 (+25.1167 pp) | 63.1714 → 76.1714 (+13.0000 pp) | 54.2667 → 85.5500 (+31.2833 pp) | 80.158 | 37.385 | 1.7251 | 4.5902 | not_met |
| activation_g64_edges | 72.3167 → 98.9167 (+26.6000 pp) | 61.5143 → 86.0571 (+24.5429 pp) | 56.0167 → 90.3833 (+34.3667 pp) | 80.158 | 38.200 | 1.8500 | 4.6903 | not_met |
| activation_only_stage3_g128 | 90.5500 → 99.5833 (+9.0333 pp) | 64.3143 → 90.1000 (+25.7857 pp) | 74.4667 → 95.2167 (+20.7500 pp) | 53.912 | 67.893 | 1.7250 | 8.3360 | not_met |

**All three activation-aware candidates remain below the good accuracy target.** Output reconstruction improves layer behavior and verification relative to matching weight-only compression, but this fixed batch does not retain near-baseline recognition.

The good limits allow at most 0.5 percentage points of LFW loss and 1 point each on CFP-FP and AgeDB. Excellent limits are 0.25/0.5/0.5 points. Read any passing result together with its ternary fraction and total file size. Full fold deviations, embedding comparisons, timing and storage decomposition are in [RESULTS.md](RESULTS.md). Tiny improvements over FP32 would not establish statistical superiority.

## Calibration source and isolation

Source: [official InsightFace CASIA training bundle](https://drive.google.com/file/d/1KxNCrXzln0lal3N4JiYl9cFOIhT78y1l/view), linked from the [pinned first-party dataset list](https://github.com/deepinsight/insightface/blob/1480e705287bc5d59f923b46c260ec6e3e4150f6/recognition/_datasets_/README.md). The bundle is `faces_webface_112x112.zip`; only its `train.idx` and `train.rec` supply calibration faces. Its verification members never supply calibration data. Non-commercial research restrictions and original image/dataset rights apply.

A seeded uniform candidate draw from 490,623 training-image records produced 128 calibration faces and 64 diagnostic faces from 192 distinct CASIA training labels. Seed: 20260930; candidate pool: 576. Deterministic duplicate-identity/content filtering follows the random rank, then assigns the fixed split. No accuracy-driven selection occurs.

Every selected JPEG is already aligned 112×112. Encoded SHA256 and strict decoded-RGB pixel SHA256 are checked against all locally retained LFW, CFP and AgeDB bin versions, including the older CFP version. Calibration and diagnostic CASIA labels and pixels are distinct. These checks exclude identical content; they do not prove that transformed copies or benchmark identities are absent.

Eight saved raw records were independently unpacked by the original MXNet 1.7 reader. Headers and original JPEG bytes matched the bounded parser exactly. JPEG pixel output differs between the legacy MXNet decoder and current OpenCV on some calibration records; calibration and diagnostic faces consistently use the declared OpenCV RGB decoder. Benchmark pixels continue to use the frozen original-MXNet caches.

The complete training RecordIO member passed ZIP CRC `237cb604` and has SHA256 `55006b18e9ed4b28e11ecbe23dc8bdf6b463b47cf07abf22d2f2e291742e143d` (2,726,043,620 bytes). Index SHA256: `ff504de074012d93ee0a08f660dba209aacf5f8c379b7c097f85917dc2e524f9`. The full archive SHA256 is unavailable because only relevant bounded ranges were fetched. A first interrupted download is preserved; the successful retry saves individually hashed 8 MiB chunks so a process/network interruption can resume without discarding verified bytes.

Face files, range caches, source records and activation tensors remain local and ignored by Git. Tracked evidence contains provenance, hashes and numeric measurements only.

## Fixed reconstruction settings

The configuration was written before strategy-C verification. Convolution inputs come from the exact FP32 teacher: 256 spatial patches per layer, with each of 128 calibration faces contributing two sampled positions. The FC captures one input per face. Batch size is 8. Stored input samples use FP16 and are expanded to FP32 for the actual output-error objective. The separate 64-face diagnostic capture uses four patches per face and one FC input per face.

Each layer starts from optimized strategy B. Nonnegative scale coordinate updates and ternary-code proposals are accepted only when the complete `mean((W X - W_hat X)^2)` decreases using the stored FP16 scales. Cross-group terms are retained. Four iterations and damping factors 1, 1/2, 1/4, 1/8 are fixed. This is a local search; it does not train network weights or propagate a quantized network's inputs through calibration. See [the derivation](docs/QUANTIZATION.md).

The two broad candidates retain the first convolution and final FC in FP16, with group sizes 128 and 64. The third ternarizes stage 3 alone with group size 128. All other untouched floating tensors, including BN, PReLU and biases, are FP16. Base-3 storage packs five codes per byte. Groups/scales add storage; dense exclusions account for the larger whole-file cost.

## Real layer and heldout diagnostics

The 64 faces are reserved for diagnostics and never enter reconstruction. Both train and heldout layer measurements use teacher inputs. Aggregate values below are reductions in the unweighted mean of per-layer output MSE normalized by that layer's teacher-output mean square. This keeps high-energy layers from dominating; absolute values for every layer remain in the saved diagnostic record.

| Candidate | Calibration relative-output-MSE reduction % | Heldout relative-output-MSE reduction % | Heldout mean embedding cosine, weight-only | Heldout mean embedding cosine, activation-aware |
| --- | ---: | ---: | ---: | ---: |
| activation_g128_edges | 61.294 | 33.723 | 0.030834 | 0.488561 |
| activation_g64_edges | 72.393 | 33.807 | 0.028831 | 0.616088 |
| activation_only_stage3_g128 | 62.392 | 29.919 | 0.240735 | 0.765680 |

Every packed layer reproduced its saved true calibration objective, and every objective trace was non-increasing. Independently rerunning three real layers per candidate reproduced the loader's dequantized weights bit for bit. Heldout embedding cosine uses raw original+flip sum followed by normalization, matching verification; it is an embedding diagnostic rather than an additional pair-accuracy benchmark.

Local teacher-input errors do not establish that accumulated errors through a wholly quantized network stay small. The limited sample count, teacher-input capture and local optimizer constrain what this batch demonstrates. Heldout results diagnose transfer; they never trigger tuning or select a winning artifact.

## Measured resources

| Operation | Wall seconds | Peak PyTorch allocated VRAM MiB |
| --- | ---: | ---: |
| Capture 128 faces | not timed | 557.03 |
| Capture 64 faces | not timed | 557.03 |
| Export activation_g128_edges | 8.33 | 105.12 |
| Export activation_g64_edges | 16.86 | 105.99 |
| Export activation_only_stage3_g128 | 6.57 | 33.00 |

All runs use the native Windows CUDA environment and the local RTX 5070 Ti with 16 GiB. VRAM is this process's PyTorch peak, not system-wide GPU consumption. Activations are loaded one layer at a time. Packed models expand into ordinary FP32 tensors for inference, so no native ternary speedup or inference-VRAM reduction is claimed.

## Reproduce

```powershell
.\.venv\Scripts\python.exe scripts/download_calibration.py
.\.venv-mxnet\Scripts\python.exe scripts/validate_calibration_records.py
.\.venv\Scripts\python.exe scripts/calibrate.py data/casia_calibration_128_64/train --provenance data/casia_calibration_128_64/train_source.json --output data/casia_activations_train128_s256 --max-images 128 --samples-per-layer 256 --batch-size 8
.\.venv\Scripts\python.exe scripts/calibrate.py data/casia_calibration_128_64/heldout --provenance data/casia_calibration_128_64/heldout_source.json --output data/casia_activations_heldout64_s256 --max-images 64 --samples-per-layer 256 --batch-size 8
.\.venv\Scripts\python.exe scripts/run_experiments.py --config configs/experiments_activation.json
# Substitute the newly printed matrix directory; diagnostics are required before the report.
.\.venv\Scripts\python.exe scripts/diagnose_activation.py --matrix results/matrix_TIMESTAMP_ID
.\.venv\Scripts\python.exe scripts/report.py
.\.venv\Scripts\python.exe scripts/report_activation.py
python scripts/plot_results.py
```

Existing valid calibration source images are reused after hash checks. Capture/export commands refuse to overwrite activation or model artifacts; reuse them or select fresh output directories and a matching configuration. Matrix resume requires its exact original configuration. All unsuccessful candidate evaluations and interrupted attempts are retained.

Diagnostic evidence: `results/evidence/activation_diagnostics_20261001T015720_373c1588.json`. Exact source/activation/model hashes, implementation snapshots and full per-layer measurements are retained with the runs.

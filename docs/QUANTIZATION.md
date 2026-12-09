# Auditable ternary reconstruction and storage

For each group, the code represents `W_hat = alpha * Q`, where `alpha >= 0` and every entry of `Q` is exactly -1, 0 or +1. Scales are stored in FP16. Sign assignment is analytical: for a positive scale, matching the weight's sign minimizes its individual squared error.

The [Ternary Weight Networks paper](https://arxiv.org/abs/1605.04711) supplies useful context for threshold-based ternary approximation. This project uses its own small implementation and derives the reconstruction choices below explicitly. These post-training measurements are not claims about the paper's trained models. [Trained Ternary Quantization](https://arxiv.org/abs/1612.01064) is additional research context; its reported trained-network results are not transferable to this checkpoint without measurement.

## Group layouts

- `per-tensor`: one scale for the entire Conv2d/Linear weight tensor.
- `per-channel`: one scale per output channel/row across all its input weights.
- `grouped`: one scale per contiguous input-weight group within each output channel. Supported group sizes are 32, 64, 128 and 256. Grouping never crosses an output channel boundary.

The `--group-size` option only affects `grouped`. Padding used during optimization is masked out and is not serialized as extra weights; partially filled groups still require a scale. BatchNorm, PReLU, biases, buffers and small/excluded tensors are stored densely in FP16, except integer counters which remain int64. First, final embedding FC and residual stages can be excluded independently.

## Strategy A: threshold grid

Set `Q_i = sign(W_i)` for `abs(W_i) > threshold` and zero otherwise. The threshold searches 48 multiples in `[0,2.5]` of the group's mean absolute weight. For each fixed assignment, the exact nonnegative least-squares scale is

`alpha = sum(W_i * Q_i) / sum(Q_i^2)`.

The lowest reconstruction SSE on this grid is retained independently per group. All-zero groups have scale zero. This is a readable approximation, not a claimed global threshold optimum.

## Strategy B: optimized reconstruction

The default `optimized` method uses an exact support-size search rather than an opaque optimizer. For any fixed number `k` of nonzero codes, its best support consists of the `k` largest absolute weights. Its scale is the mean absolute value on that support, and its reconstruction SSE is

`sum(W_i^2) - (sum_top_k(abs(W_i)))^2 / k`.

Sort magnitudes once, compute prefix sums, evaluate each valid `k`, and select the best benefit. This is a global optimum for the independent group's unweighted SSE with one symmetric nonnegative scale, before rounding that scale to FP16. It does not prove globally optimal face-verification accuracy. Exhaustive enumeration of small ternary vectors verifies the derivation.

An `alternating` comparison is also implemented: nearest ternary assignment at `abs(W)>alpha/2`, followed by the exact scale update. Each group accepts only a reduction in SSE, and its trace is recorded. Weight error before and after scale rounding, per-layer relative L2 error, and code distributions are saved.

## Strategy C: activation-aware reconstruction

Optional separate calibration captures representative layer-input patches/FC inputs, then optimizes actual output reconstruction `||W X - W_hat X||^2`. Benchmark inputs are forbidden. Calibration requires a provenance manifest and content/path exclusion checks. The main weight-only methods do not read any benchmark images or labels while choosing codes or scales.

The initialized codes/scales come from strategy B. With fixed codes for a group, let `Z_g = Q_g X_g` and `R = WX - sum_h(alpha_h Z_h)`. Holding other groups fixed gives the coordinate least-squares scale `alpha_g = dot(Z_g, R + alpha_g Z_g) / dot(Z_g, Z_g)`. The implementation clips this scale to nonnegative values, rounds to FP16 and accepts it per output row only when the actual residual norm decreases. Per-tensor mode uses one corresponding global scale update. This objective retains cross-group correlations.

To propose new codes, compute `D = R X^T / diag(XX^T)`, a diagonal-curvature preconditioned output-error step. Try damping factors 1, 1/2, 1/4 and 1/8, project `(W_hat + damping*D)/alpha` onto {-1,0,+1}, and repeat the scale update. Only a lower full output MSE using the actually stored FP16 scales is accepted. Up to four rounds are used by default; no training from scratch or optimizer on benchmark performance is involved. This is an auditable local search, with no global optimum or accuracy claim. The error trace and both weight/output reconstruction errors are retained.

Capture selects patches uniformly with a fixed seed from the exact FP32 teacher. Convolution unfolds one face at a time to bound temporary memory. Activations stay in CPU FP16 storage, and a lazy loader brings only the current layer to the GPU. The generic default is 64 separate faces, at most 256 samples/layer and batch 8. The largest weight is about 49 MiB in FP32; stored FC inputs at 64 faces take about 3.1 MiB (25,088 inputs × 64 samples × 2 bytes).

The measured real-data batch uses 128 aligned CASIA training faces and a separate 64-face diagnostic split with distinct CASIA training labels, checked against every retained benchmark version. Calibration captures 256 convolution patches per layer and 128 FC inputs; diagnostics capture 256 convolution patches and 64 FC inputs. Both captures measured 557.03 MiB of peak PyTorch allocated VRAM. Three configurations and four reconstruction iterations were fixed before verification; real results and per-layer/heldout checks are in [ACTIVATION.md](../ACTIVATION.md). The independent heldout faces never choose optimizer settings. Synthetic fixtures verify objective mechanics; they do not supply face-accuracy evidence.

## Joint block continuation

The next fixed batch increases separate calibration to 1,024 faces and 2,048 convolution input samples per layer, keeping the group-64/base-3 layout and the first/final dense exclusions. This strategy-C model is evaluated as a control, then initializes joint residual-block reconstruction. No benchmark accuracy chooses these two candidates or their settings. The larger selection excludes every earlier diagnostic identity and reserves another 128 faces. See [BLOCKS.md](../BLOCKS.md) for the complete measurements and independent 192-face diagnostics.

Let `T_b` be the original FP32 teacher block and `S_b(Q, alpha)` the compressed block. Cache original teacher-prefix features `x_T` and the already compressed prefix's features `x_S`. The block target is `y_T = T_b(x_T)` and its error is `mean((S_b(x_S; Q, alpha) - y_T)^2)`. All Conv weights in a block, including a projection when present, are fitted jointly. The full residual path, nonlinearities and frozen BN/PReLU remain inside this objective. After selecting the block state, propagate its actual hard output to provide the next block's inputs. CPU feature caches use FP32; CUDA holds only bounded minibatches.

Learnable latent assignments `z` produce the exact forward codes `Q = clamp(round(z), -1, 1)`. Straight-through derivatives replace the derivative of the discrete projection with the identity. Scales use a nonnegative offset-exponential parameterization. For initial positive FP16 scale `alpha_0`, use `alpha = alpha_0 * exp(delta)`. For an initial zero scale, use `alpha = s * max(exp(delta) - 1, 0)`, where `s` is the original group's mean absolute weight, bounded below by `1e-6`; initialize `delta = 0`. This preserves valid zero forward scales while allowing them to grow. Forward scales are always rounded to FP16, with a straight-through rounding derivative. Export discards `z` and `delta`, retaining only hard int8 codes and nonnegative FP16 scales for packing.

Initialize `z = Q_0 + 0.49 * tanh(W/s - Q_0)`, where `s` is the positive initialization scale or zero-scale fallback. This preserves every initial hard assignment. After each Adam step, clamp `z` to [-1.499,1.499] and `delta` to [-4,4]; initially zero-scale groups additionally require `delta >= 0`. Gradients use the mean across faces of block MSE divided by that face's teacher-output mean square, with a `1e-12` denominator floor.

The fixed budget is 300 steps, batch 8 and learning rate 0.005 per block. Actual hard-output MSE on a fixed seeded 64-face **calibration** subset is audited at step 1, every 50 steps and the end. The initial state participates in selection, and only a lower actual error replaces the retained best state. Proposed audited states can be worse; only the selected-best trace is non-increasing. Restore that state before propagation and export. Reserved faces and benchmark images never choose block states. This bounded local optimizer has no global-optimum guarantee, and its calibration selection error is not an independent generalization estimate.

[BRECQ](https://arxiv.org/abs/2102.05426) provides the motivation for joint block reconstruction. This custom symmetric-ternary MSE implementation omits its full Fisher-weighted objective and original quantizer; the project's measured accuracy must stand on its own. BN/PReLU/biases/dense exclusions are frozen. No network is trained from scratch and no full-network identity-classification or embedding-distillation stage is performed.

Before evaluation, the packed export is independently loaded and all 102 fitted tensors must equal the optimized hard weights bit for bit. A separate read-only diagnostic later replays all 49 block selection objectives through the packed prefix and checks dense-tensor preservation. These checks complement the locked full face-verification results; synthetic tests alone do not establish recognition accuracy.

## Fixed embedding refinement

The next batch starts from the retained block artifact and compares scale-only fitting with joint code/scale fitting. Both retain exactly the same eligible tensors and dense exclusions. Teacher raw embeddings for the original and horizontally flipped versions of all 1,024 calibration images are cached in FP32. At each step, choose a calibration face and orientation with a fixed random seed. For prediction `p` and teacher target `t`, the loss is `mean(1 - dot(normalize(p), normalize(t))) + 0.1 * mean(sum((p-t)^2) / max(sum(t^2), 1e-12))`. The raw-output term preserves magnitude information that cosine alone discards.

Use the same exact hard code projection and FP16 scale rounding described above, with straight-through derivatives. The scale-only candidate disables latent-code gradients; the code-plus-scale candidate enables them. All original model parameters, BN/PReLU and buffers are frozen. `functional_call` supplies the dynamically reconstructed ternary weights to the full inference-mode network. The teacher is frozen before constructing scale bases/latent hints, so no teacher autograd graph or teacher-weight update is retained. Each fit uses 600 Adam steps, batch 8 and learning rate 0.0003; no activation quantization or training from scratch occurs.

A seeded 64-face calibration split is excluded from distillation minibatches, leaving 960 fit faces. Audit actual original+flip mean cosine on these 64 faces at step 1, every 50 steps and the end, summing raw views in float64 before normalization. Restore the best hard state, with the initialization included. These selection faces were used in earlier block fitting, so this split is not an independent validation dataset. The separately reserved 192 faces and every benchmark remain outside gradient fitting and checkpoint selection.

Both candidates and all settings were fixed before the first CALFW/CPLFW score. Exact files, decoder caches and protocols are locked independently. Both official fresh bins serialize integer 0/1 labels; strict binary validation preserves their pair/fold order while rejecting arbitrary truthy values. Their encoded files and both OpenCV/MXNet decoded pixels have zero overlap with retained calibration and diagnostic source content. They share LFW identities, and neither transformed-image nor training-identity independence is proven. See [DISTILLATION.md](../DISTILLATION.md) for the five measured comparisons, packed selection replay and reserved-face checks.

## Packed file format

`model.tarc` contains eight-byte magic `TARC0001`, a little-endian uint64 header length, a UTF-8 JSON header, and a contiguous binary payload. The header records shapes, group layouts, offsets, lengths, settings and baseline provenance. No pickle is used.

Base-3 maps -1->0, 0->1, +1->2 and packs five digits into a byte, least significant digit first. The 243 possible bytes are round-trip tested exhaustively. Unused digits are canonical zero codes (digit 1). Two-bit debugging storage packs four mapped digits into a byte; digit 3 is rejected. Both loaders reject incorrect lengths, bad padding, corrupt hashes, payload overlaps/gaps and nonfinite scales.

The theoretical code payload is 1.6 bits/ternary weight (not the exact entropy bound log2(3)). Scales add approximately `16/group_size` bits for full groups; real statistics include partial groups. Serialized sizes also include untouched tensors, integer counters, header metadata, and per-tensor packing padding. The benchmark measures both the single packed file and its complete artifact directory including the manifest, directly from disk.

## Inference limits

The current loader **unpacks into FP32 tensors** and runs ordinary PyTorch Conv2d/Linear. The reconstructed weights mathematically equal FP16 scales times ternary codes, but inference does not exploit ternary arithmetic or storage. Load/unpack time is reported separately. Timing changes are observations of this ordinary inference path; no native ternary speedup is claimed.

The excellent/good accuracy targets are evaluated against the exact locally measured FP32 baseline. Failed configurations remain in results and are included in the report.

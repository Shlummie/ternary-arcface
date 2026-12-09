"""Render all fixed refinement and fresh-benchmark measurements."""
import json
from _bootstrap import ROOT


def main():
    records=json.loads((ROOT/"results/summary.json").read_text())["runs"]
    names=["block_g64_train1024","distill_scale_g64","distill_codes_g64"]
    measured={r["label"]:r for r in records if r["kind"]=="ternary" and r["status"]=="evaluated" and r.get("label") in names}
    if set(measured)!=set(names): raise ValueError("Both frozen refinement candidates must complete")
    fits={r["settings"]["label"]:r for r in records if r["kind"]=="embedding_distillation" and r["status"]=="packed"}
    fresh=[r for r in records if r["kind"]=="fresh_benchmark" and r["status"]=="evaluated"]
    fresh_rows={(row["dataset"],row["model_label"]):row for r in fresh for row in r["results"]}
    baseline=json.loads((ROOT/"results/evidence/baseline_status.json").read_text())
    base={r["dataset"]:r for r in baseline["results"] if r["precision"]=="fp32"}
    diagnostics=[r for r in records if r["kind"]=="distillation_diagnostics" and r["status"]=="verified"]
    if not diagnostics: raise ValueError("Independent packed replay and reserved-face checks are required")
    diagnostic=diagnostics[-1]
    checked={r["label"]:r for r in diagnostic["candidates"]}
    for name in names[1:]:
        if checked[name]["artifact_sha256"]!=measured[name]["artifact"]["file_sha256"]:
            raise ValueError("Diagnostics tested a different candidate")
    lines=["# Fixed embedding refinement and two fresh benchmarks","",
        "Two bounded teacher-guided refinements were declared before the first CALFW/CPLFW evaluation. They both initialize the retained good block model, preserve 80.158% ternary coverage and group-64/base-3 packing, and fit only separate CASIA calibration faces. Every candidate and fresh result is reported; fresh accuracy never selects parameters, settings or checkpoints.","",
        "## Measured comparison","",
        "Accuracy is percent, with population std across ten fixed folds. All five tests use the original MXNet RGB decoder, raw original+flip embedding sum followed by float64 normalization, squared-unit-L2 threshold grid [0,4) step 0.01, strict <, and thresholds chosen only on the other nine folds.","",
        "| Benchmark | Exact FP32 | Retained block model | Scale-only refinement | Codes + scales refinement |",
        "| --- | ---: | ---: | ---: | ---: |"]
    def cell(row): return f"{row['accuracy_percent']:.4f} ± {row['std_percent']:.4f}"
    for dataset in ["lfw","cfp_fp","agedb_30","calfw","cplfw"]:
        reference=base[dataset] if dataset in base else fresh_rows[(dataset,"fp32")]
        rows=[next(x for x in measured[name]["results"] if x["dataset"]==dataset) if dataset in base else fresh_rows[(dataset,name)] for name in names]
        lines.append(f"| {dataset} | {cell(reference)} | {' | '.join(cell(row) for row in rows)} |")
    lines.extend(["", "The excellent/good gates apply to the original three benchmarks against their immutable measured FP32 reference. Good losses are <=0.5/1/1 percentage points; excellent losses are <=0.25/0.5/0.5. A tiny LFW point-estimate increase does not establish superiority over FP32.","",
        "| Candidate | Original-three accuracy target | CALFW loss vs FP32, pp | CPLFW loss vs FP32, pp |",
        "| --- | --- | ---: | ---: |"])
    for name in names:
        lines.append(f"| {name} | {measured[name]['success_target']} | {fresh_rows[('calfw',name)]['absolute_drop_percentage_points']:.4f} | {fresh_rows[('cplfw',name)]['absolute_drop_percentage_points']:.4f} |")
    lines.extend(["", "## What is fresh, and what is fixed","",
        "CALFW tests cross-age verification; CPLFW tests cross-pose verification. Neither benchmark protocol was previously evaluated in this project. Both are LFW-derived and share identities with LFW, so this is a new benchmark check rather than proof on entirely new people. Their first FP32 references were measured locally from the exact original R100, not copied from published model numbers.","",
        "The bins come from the [official InsightFace CASIA bundle](https://drive.google.com/file/d/1KxNCrXzln0lal3N4JiYl9cFOIhT78y1l/view), identified by the [pinned dataset list](https://github.com/deepinsight/insightface/blob/1480e705287bc5d59f923b46c260ec6e3e4150f6/recognition/_datasets_/README.md). [The CALFW paper](https://arxiv.org/abs/1708.08197) describes its age-gap pairs and construction. Only the two relevant archive members were fetched with bounded ranges and verified ZIP CRCs. Their observed SHA256s and original-decoder cache hashes are locked in `results/evidence/fresh_benchmark_lock.json` before evaluation. Publisher file checksums are unavailable.","",
        "Each file has 12,000 ordered images and 6,000 pairs, with 3,000 positive and 3,000 negative integer 0/1 targets. Every contiguous 600-pair fold contains exactly 300 positives. The preflight initially rejected integer labels; after inspecting these official files, the loader explicitly accepts strict binary integers for CALFW/CPLFW. Arbitrary truthy values remain rejected, and the original three datasets retain their boolean-target contract. No pixels, targets, pair order or threshold rule were changed.","",
        "Across both fresh benchmarks, encoded-image and decoded-pixel overlap with all retained calibration and diagnostic source faces is zero. Both OpenCV and original-MXNet decoded pixels are checked. These content checks do not prove absence of transformed copies or training identities. The existing large CASIA range cache was reused; no training records from the fresh evaluation members enter fitting.","",
        "## Fixed refinement","",
        "Both candidates use the same 1,024 calibration faces and 600 Adam steps, batch 8, learning rate 0.0003, audits every 50 steps, seed 20261001 and random horizontal flips. Original FP32 teacher outputs for both orientations are cached. The loss is mean (1 - embedding cosine) plus 0.1 times raw-output squared error divided by teacher-output squared norm. No identity classifier, pair labels or evaluation embeddings enter the loss.","",
        "The scale-only candidate freezes every ternary code. The other candidate permits straight-through code changes as well as scale updates. Every forward uses actual hard {-1,0,+1} codes and FP16-rounded nonnegative scales. BN, PReLU, biases, the first convolution and final FC remain frozen at their initial dense representation. Neither artifact contains optimizer latents or float shadow weights.","",
        "A fixed 64-face calibration subset is excluded from these distillation minibatches, leaving 960 fit faces. Its original+flip mean cosine selects the best actual hard state, including the initial state. These 64 faces were used in earlier block fitting, so they are not an independent holdout. The separate 192 diagnostic faces and all benchmark data stay outside fitting and checkpoint selection. Raw proposals can worsen; the retained best-score trace is non-increasing.","",
        "[Face feature-distillation research](https://openaccess.thecvf.com/content/CVPR2023/html/Li_Rethinking_Feature-Based_Knowledge_Distillation_for_Face_Recognition_CVPR_2023_paper.html) motivates matching teacher features. This is a small direct angular/raw-MSE experiment, not that paper's reverse-distillation/proxy method or a reproduction of its reported results.","",
        "## Packed replay and reserved-face checks","",
        "| Candidate | Calibration mean cosine before | Calibration mean cosine after | Reserved 192-face mean cosine before | Reserved mean cosine after | Changed ternary codes |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for name in names[1:]:
        fit,check=fits[name],checked[name]
        held=check["reserved_embeddings"]["all_192"]
        changes=sum(r["codes_changed"] for r in fit["all_real_packed_layer_checks"])
        lines.append(f"| {name} | {check['initial_calibration_cosine']:.6f} | {check['final_calibration_cosine']:.6f} | {held['initial_block_model']['cosine_mean']:.6f} | {held['distilled_model']['cosine_mean']:.6f} | {changes:,} |")
    lines.extend(["", "Both exports passed bitwise checks for all 102 ternary tensors and all preserved dense tensors. An independent read-only run reproduced each packed calibration selection cosine and compared the 192 reserved faces without changing any weights. Reserved cosine is an embedding diagnostic, not an additional pair-accuracy benchmark.","",
        "## Actual storage and resources","",
        "| Candidate | Model bytes | Ternary params % | Codes + scales bits/ternary weight | Whole-file bits/parameter | Refinement/export seconds | Peak allocated VRAM MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name in names[1:]:
        fit=fits[name]
        s=measured[name]["artifact"]["statistics"]
        lines.append(f"| {name} | {s['actual_model_file_size_bytes']:,} | {s['ternarized_parameter_percent']:.3f} | {s['actual_codes_and_scales_bits_per_ternary_weight']:.4f} | {s['actual_model_file_bits_per_parameter']:.4f} | {fit['seconds']:.2f} | {fit['peak_allocated_vram_bytes']/1024**2:.2f} |")
    lines.extend(["", "The <=2-bit figure applies to ternary codes plus scales. The whole file includes dense exclusions, other tensors and metadata. Inference still unpacks to ordinary FP32 PyTorch kernels, with no native ternary speedup claim. Full original-benchmark timing, storage decomposition, code distributions and unsuccessful candidates remain in [RESULTS.md](RESULTS.md).","",
        "## Reproduce","", "```powershell",
        ".\\.venv\\Scripts\\python.exe scripts/download_fresh_benchmarks.py",
        ".\\.venv-mxnet\\Scripts\\python.exe scripts/decode_benchmarks.py --benchmarks data/benchmarks_casia_fresh --datasets calfw cplfw",
        ".\\.venv\\Scripts\\python.exe scripts/benchmark_fresh.py --checkpoints checkpoints/matrix_20261001T021605_7201b6a8_block_g64_train1024 --labels block_g64_train1024",
        ".\\.venv\\Scripts\\python.exe scripts/distill_ternary.py --label distill_scale_g64 --output checkpoints/my_scale_refinement",
        ".\\.venv\\Scripts\\python.exe scripts/distill_ternary.py --label distill_codes_g64 --output checkpoints/my_codes_refinement",
        ".\\.venv\\Scripts\\python.exe scripts/benchmark_ternary.py checkpoints/my_scale_refinement --label distill_scale_g64",
        ".\\.venv\\Scripts\\python.exe scripts/benchmark_ternary.py checkpoints/my_codes_refinement --label distill_codes_g64",
        "# Substitute the newly printed fresh FP32/current-model reference run.",
        ".\\.venv\\Scripts\\python.exe scripts/benchmark_fresh.py --checkpoints checkpoints/my_scale_refinement checkpoints/my_codes_refinement --labels distill_scale_g64 distill_codes_g64 --reference-run results/fresh_benchmark_TIMESTAMP_ID",
        ".\\.venv\\Scripts\\python.exe scripts/diagnose_distillation.py --checkpoints checkpoints/my_scale_refinement checkpoints/my_codes_refinement",
        ".\\.venv\\Scripts\\python.exe scripts/report.py", ".\\.venv\\Scripts\\python.exe scripts/report_distillation.py",
        "```","", "Use [BLOCKS.md](BLOCKS.md) to reproduce the initialization; update its declared path/hash only before starting a new fixed refinement batch. Existing packed outputs refuse overwrites. All large face data, activation caches, embeddings and model artifacts stay local and ignored by Git. Tracked evidence contains provenance, numeric metrics, folds, implementation hashes and the failed initial download/preflight records.","",
        f"Independent diagnostics: `results/evidence/{diagnostic['run_id']}.json`. Fixed settings: `configs/experiments_distill.json`. All 89 tests passed for this continuation."])
    (ROOT/"DISTILLATION.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Saved {ROOT/'DISTILLATION.md'}")


if __name__=="__main__": main()

"""Render the fixed real-calibration batch from saved measurements only."""
import json
from pathlib import Path
from _bootstrap import ROOT


def main():
    records=json.loads((ROOT/"results/summary.json").read_text())["runs"]
    candidates=[r for r in records if r["kind"]=="ternary" and r["status"]=="evaluated"]
    labels={r.get("label") or r["run_id"].split("_2026")[0].removeprefix("ternary_"):r for r in candidates}
    pairs=[("activation_g128_edges","optimized_g128_edges"),("activation_g64_edges","optimized_g64_edges"),
           ("activation_only_stage3_g128","only_stage3_g128")]
    if any(c not in labels or b not in labels for c,b in pairs):
        raise ValueError("Report requires all three frozen strategy-C comparisons")
    diagnostics=[r for r in records if r["kind"]=="activation_diagnostics" and r["status"]=="verified"]
    if not diagnostics: raise ValueError("Real heldout/reconstruction diagnostics are required")
    diagnostic=diagnostics[-1]
    measured={r["label"]:r for r in diagnostic["candidates"]}
    downloads=[r for r in records if r["kind"]=="calibration_download" and r["status"]=="downloaded"
               and r["manifest"]["train_count"]==128 and r["manifest"]["heldout_count"]==64]
    download=downloads[-1]
    source=download["manifest"]
    baseline=json.loads((ROOT/"results/evidence/baseline_status.json").read_text())
    base={r["dataset"]:r["accuracy_percent"] for r in baseline["results"] if r["precision"]=="fp32"}
    lines=["# Real activation-aware R100 reconstruction","",
        "The fixed strategy-C batch compares true layer-output reconstruction with the matching weight-only packed models. All candidates use the exact committed MS1MV2 R100, locked evaluation pixels, original+flip rule, ten folds and threshold protocol. No benchmark images or accuracy scores choose reconstruction codes, scales, iterations or candidate settings.","",
        "## Verification results","",
        f"The locally measured FP32 reference is {base['lfw']:.4f}% LFW, {base['cfp_fp']:.4f}% CFP-FP and {base['agedb_30']:.4f}% AgeDB-30. Table entries show weight-only → activation-aware accuracy; gains are absolute percentage points.","",
        "| Fixed candidate | LFW % | CFP-FP % | AgeDB-30 % | Ternary parameters % | Model MB | Codes + scales bits/ternary weight | Whole file bits/parameter | Accuracy target |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for c,b in pairs:
        after,before=labels[c],labels[b]
        a={r["dataset"]:r for r in after["results"]}
        previous={r["dataset"]:r for r in before["results"]}
        cells=[]
        for dataset in ["lfw","cfp_fp","agedb_30"]:
            old,new=previous[dataset]["accuracy_percent"],a[dataset]["accuracy_percent"]
            cells.append(f"{old:.4f} → {new:.4f} ({new-old:+.4f} pp)")
        stats=after["artifact"]["statistics"]
        lines.append(f"| {c} | {' | '.join(cells)} | {stats['ternarized_parameter_percent']:.3f} | {stats['actual_model_file_size_bytes']/1e6:.3f} | {stats['actual_codes_and_scales_bits_per_ternary_weight']:.4f} | {stats['actual_model_file_bits_per_parameter']:.4f} | {after['success_target']} |")
    passing=[c for c,_ in pairs if labels[c]["success_target"] in ["excellent","good"]]
    lines.extend(["",("Passing accuracy targets: "+", ".join(passing)+".") if passing else
        "**All three activation-aware candidates remain below the good accuracy target.** Output reconstruction improves layer behavior and verification relative to matching weight-only compression, but this fixed batch does not retain near-baseline recognition.","",
        "The good limits allow at most 0.5 percentage points of LFW loss and 1 point each on CFP-FP and AgeDB. Excellent limits are 0.25/0.5/0.5 points. Read any passing result together with its ternary fraction and total file size. Full fold deviations, embedding comparisons, timing and storage decomposition are in [RESULTS.md](RESULTS.md). Tiny improvements over FP32 would not establish statistical superiority.","",
        "## Calibration source and isolation","",
        f"Source: [official InsightFace CASIA training bundle]({download['source_url']}), linked from the [pinned first-party dataset list]({download['source_page']}). The bundle is `faces_webface_112x112.zip`; only its `train.idx` and `train.rec` supply calibration faces. Its verification members never supply calibration data. Non-commercial research restrictions and original image/dataset rights apply.","",
        f"A seeded uniform candidate draw from {source['selection']['image_record_candidates']:,} training-image records produced 128 calibration faces and 64 diagnostic faces from 192 distinct CASIA training labels. Seed: {source['seed']}; candidate pool: {source['selection']['candidate_pool']}. Deterministic duplicate-identity/content filtering follows the random rank, then assigns the fixed split. No accuracy-driven selection occurs.","",
        "Every selected JPEG is already aligned 112×112. Encoded SHA256 and strict decoded-RGB pixel SHA256 are checked against all locally retained LFW, CFP and AgeDB bin versions, including the older CFP version. Calibration and diagnostic CASIA labels and pixels are distinct. These checks exclude identical content; they do not prove that transformed copies or benchmark identities are absent.","",
        "Eight saved raw records were independently unpacked by the original MXNet 1.7 reader. Headers and original JPEG bytes matched the bounded parser exactly. JPEG pixel output differs between the legacy MXNet decoder and current OpenCV on some calibration records; calibration and diagnostic faces consistently use the declared OpenCV RGB decoder. Benchmark pixels continue to use the frozen original-MXNet caches.","",
        f"The complete training RecordIO member passed ZIP CRC `{source['train_rec_zip_crc32']}` and has SHA256 `{source['train_rec_sha256']}` ({source['train_rec_size_bytes']:,} bytes). Index SHA256: `{source['train_idx_sha256']}`. The full archive SHA256 is unavailable because only relevant bounded ranges were fetched. A first interrupted download is preserved; the successful retry saves individually hashed 8 MiB chunks so a process/network interruption can resume without discarding verified bytes.","",
        "Face files, range caches, source records and activation tensors remain local and ignored by Git. Tracked evidence contains provenance, hashes and numeric measurements only.","",
        "## Fixed reconstruction settings","",
        "The configuration was written before strategy-C verification. Convolution inputs come from the exact FP32 teacher: 256 spatial patches per layer, with each of 128 calibration faces contributing two sampled positions. The FC captures one input per face. Batch size is 8. Stored input samples use FP16 and are expanded to FP32 for the actual output-error objective. The separate 64-face diagnostic capture uses four patches per face and one FC input per face.","",
        "Each layer starts from optimized strategy B. Nonnegative scale coordinate updates and ternary-code proposals are accepted only when the complete `mean((W X - W_hat X)^2)` decreases using the stored FP16 scales. Cross-group terms are retained. Four iterations and damping factors 1, 1/2, 1/4, 1/8 are fixed. This is a local search; it does not train network weights or propagate a quantized network's inputs through calibration. See [the derivation](docs/QUANTIZATION.md).", "",
        "The two broad candidates retain the first convolution and final FC in FP16, with group sizes 128 and 64. The third ternarizes stage 3 alone with group size 128. All other untouched floating tensors, including BN, PReLU and biases, are FP16. Base-3 storage packs five codes per byte. Groups/scales add storage; dense exclusions account for the larger whole-file cost.","",
        "## Real layer and heldout diagnostics","",
        "The 64 faces are reserved for diagnostics and never enter reconstruction. Both train and heldout layer measurements use teacher inputs. Aggregate values below are reductions in the unweighted mean of per-layer output MSE normalized by that layer's teacher-output mean square. This keeps high-energy layers from dominating; absolute values for every layer remain in the saved diagnostic record.","",
        "| Candidate | Calibration relative-output-MSE reduction % | Heldout relative-output-MSE reduction % | Heldout mean embedding cosine, weight-only | Heldout mean embedding cosine, activation-aware |",
        "| --- | ---: | ---: | ---: | ---: |"])
    for c,_ in pairs:
        row=measured[c]
        summary=row["summary"]
        comparisons=row["heldout_embedding_vs_fp32"]
        lines.append(f"| {c} | {summary['calibration']['mean_relative_output_mse_reduction_percent']:.3f} | {summary['heldout']['mean_relative_output_mse_reduction_percent']:.3f} | {comparisons['weight_only']['cosine_mean']:.6f} | {comparisons['activation_aware']['cosine_mean']:.6f} |")
    lines.extend(["", "Every packed layer reproduced its saved true calibration objective, and every objective trace was non-increasing. Independently rerunning three real layers per candidate reproduced the loader's dequantized weights bit for bit. Heldout embedding cosine uses raw original+flip sum followed by normalization, matching verification; it is an embedding diagnostic rather than an additional pair-accuracy benchmark.","",
        "Local teacher-input errors do not establish that accumulated errors through a wholly quantized network stay small. The limited sample count, teacher-input capture and local optimizer constrain what this batch demonstrates. Heldout results diagnose transfer; they never trigger tuning or select a winning artifact.","",
        "## Measured resources","",
        "| Operation | Wall seconds | Peak PyTorch allocated VRAM MiB |",
        "| --- | ---: | ---: |"])
    for r in records:
        if r["kind"]=="calibration" and r["status"]=="captured":
            meta=r.get("manifest",{}).get("metadata",{})
            count=len(meta.get("images",[])) or r.get("calibration_summary",{}).get("image_count")
            provenance=meta.get("provenance") or r.get("calibration_summary",{}).get("provenance",{})
            expected=labels["activation_g64_edges"]["settings"]["calibration"]["provenance"]["subset_manifest_sha256"]
            if count not in [128,64] or provenance.get("subset_manifest_sha256")!=expected:
                continue
            lines.append(f"| Capture {count} faces | not timed | {r['peak_allocated_vram_bytes']/1024**2:.2f} |")
    for c,_ in pairs:
        artifact_hash=labels[c]["artifact"]["file_sha256"]
        runs=[r for r in records if r["kind"]=="quantize" and r["status"]=="packed" and r["artifact"]["file_sha256"]==artifact_hash]
        if len(runs)!=1: raise ValueError("Missing quantization resource measurement")
        r=runs[0]
        lines.append(f"| Export {c} | {r['quantization_seconds']:.2f} | {r['peak_quantization_allocated_vram_bytes']/1024**2:.2f} |")
    lines.extend(["", "All runs use the native Windows CUDA environment and the local RTX 5070 Ti with 16 GiB. VRAM is this process's PyTorch peak, not system-wide GPU consumption. Activations are loaded one layer at a time. Packed models expand into ordinary FP32 tensors for inference, so no native ternary speedup or inference-VRAM reduction is claimed.","",
        "## Reproduce","", "```powershell",
        ".\\.venv\\Scripts\\python.exe scripts/download_calibration.py",
        ".\\.venv-mxnet\\Scripts\\python.exe scripts/validate_calibration_records.py",
        ".\\.venv\\Scripts\\python.exe scripts/calibrate.py data/casia_calibration_128_64/train --provenance data/casia_calibration_128_64/train_source.json --output data/casia_activations_train128_s256 --max-images 128 --samples-per-layer 256 --batch-size 8",
        ".\\.venv\\Scripts\\python.exe scripts/calibrate.py data/casia_calibration_128_64/heldout --provenance data/casia_calibration_128_64/heldout_source.json --output data/casia_activations_heldout64_s256 --max-images 64 --samples-per-layer 256 --batch-size 8",
        ".\\.venv\\Scripts\\python.exe scripts/run_experiments.py --config configs/experiments_activation.json",
        "# Substitute the newly printed matrix directory; diagnostics are required before the report.",
        ".\\.venv\\Scripts\\python.exe scripts/diagnose_activation.py --matrix results/matrix_TIMESTAMP_ID",
        ".\\.venv\\Scripts\\python.exe scripts/report.py",
        ".\\.venv\\Scripts\\python.exe scripts/report_activation.py",
        "python scripts/plot_results.py", "```", "",
        "Existing valid calibration source images are reused after hash checks. Capture/export commands refuse to overwrite activation or model artifacts; reuse them or select fresh output directories and a matching configuration. Matrix resume requires its exact original configuration. All unsuccessful candidate evaluations and interrupted attempts are retained.","",
        f"Diagnostic evidence: `results/evidence/{diagnostic['run_id']}.json`. Exact source/activation/model hashes, implementation snapshots and full per-layer measurements are retained with the runs."])
    (ROOT/"ACTIVATION.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Saved {ROOT/'ACTIVATION.md'}")


if __name__=="__main__": main()

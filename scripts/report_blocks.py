"""Render the fixed larger-calibration/block continuation from saved evidence."""
import json
from _bootstrap import ROOT


def main():
    records=json.loads((ROOT/"results/summary.json").read_text())["runs"]
    labels={r["label"]:r for r in records if r["kind"]=="ternary" and r["status"]=="evaluated" and r.get("label")}
    names=["activation_g64_edges","activation_g64_train1024","block_g64_train1024"]
    if any(name not in labels for name in names):
        raise ValueError("All fixed continuation comparisons are required")
    result=labels["block_g64_train1024"]
    artifact=result["artifact"]
    stats=artifact["statistics"]
    block_runs=[r for r in records if r["kind"]=="block_reconstruction" and r["status"]=="packed"
                and r["artifact"]["file_sha256"]==artifact["file_sha256"]]
    diagnostics=[r for r in records if r["kind"]=="block_diagnostics" and r["status"]=="verified"
                 and r["block_artifact_sha256"]==artifact["file_sha256"]]
    if len(block_runs)!=1 or len(diagnostics)!=1:
        raise ValueError("A unique successful reconstruction and independent diagnostic are required")
    run,diagnostic=block_runs[0],diagnostics[0]
    baseline=json.loads((ROOT/"results/evidence/baseline_status.json").read_text())
    base={r["dataset"]:r for r in baseline["results"] if r["precision"]=="fp32"}
    source_runs=[r for r in records if r["kind"]=="calibration_download" and r["status"]=="downloaded"
                 and r["manifest"]["train_count"]==1024 and r["manifest"]["heldout_count"]==128]
    if len(source_runs)!=1: raise ValueError("The declared larger source split is required")
    download=source_runs[0]
    source=download["manifest"]
    captures=[r for r in records if r["kind"]=="calibration" and r["status"]=="captured"
              and (r.get("manifest",{}).get("metadata",{}).get("provenance") or
                    r.get("calibration_summary",{}).get("provenance",{})).get("subset_manifest_sha256")
              ==run["settings"]["calibration"]["provenance"]["subset_manifest_sha256"]]
    if len(captures)!=1: raise ValueError("The declared larger activation capture is required")
    capture=captures[0]
    settings=run["settings"]["block_reconstruction"]
    combined=(result["success_target"] in ["good","excellent"] and stats["ternarized_parameter_percent"]>50
              and stats["actual_codes_and_scales_bits_per_ternary_weight"]<=2)
    lines=["# Larger calibration and joint R100 block reconstruction","",
        f"**Combined majority-ternary goal: {'met' if combined else 'unmet'}. Accuracy target: {result['success_target']}.** This fixed continuation starts from the exact committed official MS1MV2 R100. The baseline, benchmark pixels, pairs, ten folds, threshold grid and raw original+flip normalization are unchanged. No evaluation images or accuracy scores enter reconstruction or checkpoint selection.","",
        "## Measured verification","",
        "Accuracy is percent, with population standard deviation across the ten fixed folds. The larger-calibration control and block candidate share group-64 scales, base-3 packing, first/final weight exclusions and the same 1,024 calibration faces.","",
        "| Model | LFW % | CFP-FP % | AgeDB-30 % | Ternary parameters % | Model MB |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    def scores(rows):
        return " | ".join(f"{rows[name]['accuracy_percent']:.4f} ± {rows[name]['std_percent']:.4f}" for name in ["lfw","cfp_fp","agedb_30"])
    fp32_bytes=base["lfw"]["weight_file_size_bytes"]
    lines.append(f"| Exact FP32 baseline | {scores(base)} | 0 | {fp32_bytes/1e6:.3f} |")
    descriptions=["Earlier 128-face layer reconstruction","1,024-face layer reconstruction","1,024-face joint block reconstruction"]
    for name,description in zip(names,descriptions):
        r=labels[name]
        rows={x["dataset"]:x for x in r["results"]}
        s=r["artifact"]["statistics"]
        lines.append(f"| {description} | {scores(rows)} | {s['ternarized_parameter_percent']:.3f} | {s['actual_model_file_size_bytes']/1e6:.3f} |")
    rows={r["dataset"]:r for r in result["results"]}
    drops=[rows[name]["absolute_drop_percentage_points"] for name in ["lfw","cfp_fp","agedb_30"]]
    margin=1-rows["cfp_fp"]["absolute_drop_percentage_points"]
    lines.extend(["",f"Block-candidate losses against exact FP32: **{drops[0]:.4f} pp LFW, {drops[1]:.4f} pp CFP-FP, {drops[2]:.4f} pp AgeDB-30**. Good limits are 0.5/1/1 points; excellent limits are 0.25/0.5/0.5 points. The excellent target is not met. The CFP-FP good-limit margin is {margin:.4f} points, only one pair out of 7,000. Passing the predefined point-estimate gate does not establish statistical equivalence or performance on new datasets.","",
        "Increasing calibration alone improves the earlier model but remains below the good limits. Jointly fitting each residual block with inputs from the compressed prefix produces the larger improvement. These two fixed comparisons do not establish an optimum sample count or a universal layer ranking.","",
        "## Fixed data and settings","",
        f"The [official CASIA training bundle]({download['source_url']}) supplies only `train.idx` and `train.rec`; the [pinned InsightFace dataset list]({download['source_page']}) records its provenance. A seeded draw spans {source['selection']['image_record_candidates']:,} training-image records, with a {source['selection']['candidate_pool']:,}-record candidate pool. Deterministic identity/content filtering selects 1,024 training faces and 128 new diagnostic faces from 1,152 distinct CASIA labels. Seed: {source['seed']}.","",
        "The earlier 64 reserved CASIA labels and their content are excluded from the entire new selection. All 192 diagnostic faces are absent from fitting and block-state selection. Encoded-file and decoded-RGB hashes are checked against every retained LFW, CFP and AgeDB version. These checks exclude identical content; benchmark-identity and transformed-image disjointness are not proven. Labels are used only for split separation, never as a training loss.","",
        f"The source expansion used only previously verified cached ranges, fetching {download.get('network_bytes_fetched',source.get('network_bytes_fetched','not recorded'))} new network bytes. The complete training member passed CRC `{source['train_rec_zip_crc32']}` and SHA256 `{source['train_rec_sha256']}`. Index SHA256: `{source['train_idx_sha256']}`. Eight saved records independently matched original MXNet headers/JPEG bytes. Calibration uses the declared OpenCV RGB decoder; benchmark pixels remain the locked original-MXNet caches.","",
        "Layer reconstruction captures 2,048 convolution input patches (two per calibration face) and 1,024 FC inputs, then runs the existing four-iteration true-output-error method. Its packed output initializes the block candidate. The two-candidate configuration was fixed before this continuation's verification; settings and its exact config hash are preserved in `configs/experiments_blocks.json` and `results/evidence/block_matrix.json`.","",
        f"The block optimizer processes all {len(run['blocks'])} residual blocks sequentially. Within a block, it jointly adjusts conv1, conv2 and any projection codes/scales. The target is the original FP32 teacher block on original teacher features; the input is the already compressed prefix's actual features. Features remain FP32 in CPU caches, and only minibatches go to CUDA. Fixed settings: {settings['steps']} Adam steps per block, batch {settings['batch_size']}, learning rate {settings['learning_rate']}, error audit every {settings['audit_every']} steps, and seed {settings['seed']} plus a fixed block index offset.","",
        f"Forward weights are always hard `scale_FP16 × {{-1,0,+1}}`. Straight-through derivatives propose code/scale updates; per-face teacher-energy-normalized MSE supplies gradients. Actual hard-output MSE on a fixed {settings['selection_faces']}-face calibration subset selects the best state, including the initial state. Audit proposals can worsen; the retained best-error trace cannot. That subset is part of calibration, with no independent-validation claim. BN, PReLU, biases and all other dense tensors stay frozen at their initial FP16 representation. No network is trained from scratch, and no identity classifier or full-network distillation is introduced.","",
        "[BRECQ](https://arxiv.org/abs/2102.05426) motivates fitting blocks together. This is a custom symmetric-ternary MSE adaptation, without BRECQ's full Fisher-weighted objective or its original quantizer; no reproduction of that paper's reported accuracy is claimed. See [the explicit derivation](docs/QUANTIZATION.md).","",
        "## Independent checks and reserved faces","",
        f"The packed export reproduced all {len(run['all_real_packed_layer_checks'])} optimized hard ternary weight tensors bit for bit. A separate read-only run independently replayed all {len(diagnostic['independent_packed_block_objective_checks'])} saved initial/final block objectives through the final packed prefix. Every selected error trace was non-increasing. Preserved dense tensors matched the initialization artifact bit for bit. Neither replay nor the reserved-face checks changed parameters.","",
        "Reserved embeddings use the same raw original+flip sum and normalization as verification. They measure transfer to faces outside calibration, without pair thresholds or additional verification-accuracy claims.","",
        "| Reserved split | Faces | Mean cosine vs FP32, larger layer calibration | Mean cosine vs FP32, joint blocks | Minimum cosine, joint blocks |",
        "| --- | ---: | ---: | ---: | ---: |"])
    for key,title in [("previous_64","Earlier reserved faces"),("new_128","New reserved faces"),("all_192","All reserved faces")]:
        comparison=diagnostic["reserved_embedding_vs_fp32"][key]
        before,after=comparison["larger_calibration"],comparison["block_reconstruction"]
        lines.append(f"| {title} | {after['count']} | {before['cosine_mean']:.6f} | {after['cosine_mean']:.6f} | {after['cosine_min']:.6f} |")
    storage=artifact["storage"]
    performance=result["results"][0]["performance"]
    peak=max(r["peak_evaluation_vram_bytes"] for r in result["results"])
    lines.extend(["", "## Real storage and measured resources","",
        f"**{stats['ternarized_parameter_count']:,} of {stats['parameter_count']:,} parameters ({stats['ternarized_parameter_percent']:.3f}%) are ternary.** Their actual codes plus FP16 scales cost {stats['actual_codes_and_scales_bits_per_ternary_weight']:.4f} bits/weight. The complete file averages {stats['actual_model_file_bits_per_parameter']:.4f} bits/parameter because it includes the dense first convolution/final FC, other floating tensors, integer buffers and metadata. The <=2-bit claim applies to the ternary portion, not the whole model.","",
        "| Stored component | Bytes |","| --- | ---: |",
        f"| Base-3 codes | {storage['codes_bytes']:,} |",f"| FP16 scales | {storage['scales_bytes']:,} |",
        f"| Dense untouched tensors and integer buffers | {storage['untouched_tensor_bytes']:,} |",
        f"| Header/metadata | {storage['metadata_bytes_in_model_file']:,} |",
        f"| Total model.tarc | {stats['actual_model_file_size_bytes']:,} |",
        f"| Complete artifact directory including manifest | {result['actual_artifact_directory_bytes']:,} |","",
        f"The model file is {fp32_bytes/stats['actual_model_file_size_bytes']:.3f}× smaller than the actual FP32 file. It contains no float shadow copy or optimizer latents. SHA256: `{artifact['file_sha256']}`.","",
        f"Successful joint reconstruction and export took {run['quantization_seconds']:.2f} seconds, peaking at {run['peak_quantization_allocated_vram_bytes']/1024**2:.2f} MiB of PyTorch allocated VRAM. The largest tracked simultaneous CPU feature caches total {run['peak_cached_feature_bytes']/1024**3:.3f} GiB; that is feature-cache storage, not total process RAM. The 1,024-face teacher-input capture peaked at {capture['peak_allocated_vram_bytes']/1024**2:.2f} MiB of allocated VRAM.","",
        f"Inference unpacks into ordinary FP32 PyTorch tensors. The measured forward-only batch-32 throughput is {performance['throughput_images_per_second']:.2f} images/s, batch latency {performance['batch_latency_ms_mean']:.3f} ms and batch-one latency {performance['single_image_latency_ms_mean']:.3f} ms. Evaluation peak allocated VRAM is {peak/1024**2:.2f} MiB; load/unpack/transfer took {result['load_unpack_and_transfer_seconds']:.3f} seconds. These are ordinary-kernel observations, without a claimed native ternary speedup or compressed inference VRAM. Full protocol/timing caveats and all failed candidates remain in [RESULTS.md](RESULTS.md).","",
        "## Preserved failure and reproduction","",
        "The first block attempt stopped before optimizing any block because it rejected valid zero FP16 scales in the initialization. The implementation now preserves exact zero initialization and permits learning a nonnegative scale; a focused test verifies both behaviors. No candidate settings changed for the retry. The failed evidence record and matrix entry remain retained alongside the successful run.","",
        "Run the [README commands](README.md#joint-residual-block-reconstruction) from the native Windows repository. Source/activation/model exports refuse to overwrite existing artifacts. Matrix resume requires its exact original configuration. The offline source mode requires the complete verified range cache; omit it to fetch missing public ranges. Use fresh output names and a matching configuration for a new capture. Checkpoints, faces and caches remain local and ignored by Git.","",
        f"Successful reconstruction evidence: `results/evidence/{run['run_id']}.json`. Independent replay/heldout evidence: `results/evidence/{diagnostic['run_id']}.json`. Full locked LFW/CFP-FP/AgeDB evaluation: `results/evidence/{result['run_id']}.json`."])
    (ROOT/"BLOCKS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Saved {ROOT/'BLOCKS.md'}")


if __name__=="__main__": main()

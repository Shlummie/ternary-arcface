"""Render measured JSON results into CSV and Markdown; missing values stay missing."""
import csv
import json
import re
from _bootstrap import ROOT
from ternary_arcface.utils import save_json


def show(value,digits=4):
    return "not measured" if value is None else f"{value:.{digits}f}"


def candidate_label(run):
    matched=re.fullmatch(r"ternary_(.+)_\d{8}T\d{6}_[0-9a-f]{8}",run["run_id"])
    return run.get("label") or (matched.group(1) if matched else run["run_id"])


def render_candidates(records):
    candidates=[r for r in records if r["kind"]=="ternary"]
    lines=["", "## Packed candidates", "",
        "Each candidate uses the same locked images, folds, flip rule and exact-checkpoint FP32 reference. Drops are absolute percentage points. Unsuccessful candidates remain included.","",
        "| Candidate | LFW % | CFP-FP % | AgeDB-30 % | Ternary params % | Model MB | Codes + scales bits/ternary weight | Whole model bits/param | Accuracy target |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for run in candidates:
        results={row["dataset"]:row for row in run.get("results",[])}
        stats=run["artifact"]["statistics"]
        accuracy=[show(results.get(name,{}).get("accuracy_percent")) for name in ["lfw","cfp_fp","agedb_30"]]
        lines.append(f"| {candidate_label(run)} | {' | '.join(accuracy)} | {show(stats['ternarized_parameter_percent'],3)} | {show(stats['actual_model_file_size_bytes']/1e6,3)} | {show(stats['actual_codes_and_scales_bits_per_ternary_weight'],4)} | {show(stats['actual_model_file_bits_per_parameter'],4)} | {run.get('success_target',run['status'])} |")
    evaluated=[r for r in candidates if r["status"]=="evaluated"]
    if evaluated and not any(r.get("success_target") in ["excellent","good"] for r in evaluated):
        lines.extend(["",f"**None of the {len(evaluated)} fully evaluated candidates meets the excellent or good accuracy target.** Storage compression works, but this weight-only reconstruction batch does not preserve near-baseline verification. A smaller weight SSE does not guarantee better verification accuracy."])
    primary=[r for r in evaluated if r.get("settings",{}).get("method") in ["threshold","optimized","alternating"] and not candidate_label(r).startswith("only_")]
    if primary and not any(r.get("success_target") in ["excellent","good"] for r in primary):
        lines.extend(["",f"The initial {len(primary)} broad ternary candidates all miss the accuracy targets. Component-only candidates isolate where degradation starts; any passing accuracy target on a small subset must be read alongside its ternary parameter fraction and whole-file storage cost."])
    combined=[r for r in evaluated if r["artifact"]["statistics"]["ternarized_parameter_percent"]>50
        and r["artifact"]["statistics"]["actual_codes_and_scales_bits_per_ternary_weight"]<=2
        and r.get("success_target") in ["excellent","good"]]
    if evaluated and not combined:
        lines.extend(["", "**The combined goal remains unmet:** no measured candidate ternarizes a majority of parameters at <=2 code-plus-scale bits per ternary weight while meeting the good or excellent accuracy limits."])
    elif combined:
        names=", ".join(candidate_label(r) for r in combined)
        lines.extend(["",f"**The combined goal is met by {names}:** a majority of parameters is ternary at <=2 code-plus-scale bits per ternary weight, with verification inside the predefined accuracy limits. Dense exclusions and metadata remain included in the separate whole-file cost. See [BLOCKS.md](BLOCKS.md) for the fixed continuation and independent checks."])
    isolated={candidate_label(r):r for r in evaluated if candidate_label(r).startswith("only_")}
    if all(name in isolated for name in ["only_fc_g128","only_stage2_g128","only_stage3_g128","only_stage4_g128"]):
        fc=isolated["only_fc_g128"]
        stage3=isolated["only_stage3_g128"]
        cfp3=next(row for row in stage3["results"] if row["dataset"]=="cfp_fp")
        lines.extend(["", "The component batch finds the final FC relatively tolerant: FC-only reaches the excellent accuracy limits while ternarizing only "
            f"{show(fc['artifact']['statistics']['ternarized_parameter_percent'],3)}% of parameters. Stage 4 alone meets the good limits. Stages 2 and 3 cause large losses; stage 3 alone ternarizes "
            f"{show(stage3['artifact']['statistics']['ternarized_parameter_percent'],3)}% and measures {show(cfp3['accuracy_percent'])}% CFP-FP. These findings apply to this fixed grouped-128 method and checkpoint. They do not establish universal layer rankings, and tiny gains over FP32 are not evidence of statistical improvement."])
    lines.extend(["", "![Measured compression versus verification loss](docs/figures/accuracy_vs_storage.png)","",
        "The plotted x-axis includes all untouched tensors and metadata. Component-only measurements spend most storage on FP16 weights; their low accuracy loss would not by itself establish a compact majority-ternary model."])
    lines.extend(["", "## Accuracy losses and embedding changes", "",
        "| Candidate | Dataset | Fold std % | Drop pp | Accuracy retention % | Mean embedding cosine | Minimum cosine |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for run in candidates:
        for row in run.get("results",[]):
            comparison=row.get("embedding_comparison",{})
            lines.append(f"| {candidate_label(run)} | {row['dataset']} | {show(row.get('std_percent'))} | {show(row.get('absolute_drop_percentage_points'))} | {show(row.get('relative_accuracy_retention_percent'))} | {show(comparison.get('cosine_mean'),6)} | {show(comparison.get('cosine_min'),6)} |")
    lines.extend(["", "## Measured ordinary PyTorch inference", "",
        "Packed files are unpacked into FP32 before inference. These synchronized forward-only measurements provide no native ternary speedup or inference-VRAM compression claim. Timings vary between runs and include no decoding or unpacking. VRAM includes the expanded model. MB means 1,000,000 bytes; MiB means 1,048,576 bytes.","",
        "| Candidate | Batch images/sec | Batch latency ms | Single latency ms | Peak allocated MiB | Load/unpack/transfer sec | Full artifact bytes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for run in candidates:
        if not run.get("results"):
            continue
        perf=run["results"][0]["performance"]
        peaks=[r["peak_evaluation_vram_bytes"] for r in run["results"] if r.get("peak_evaluation_vram_bytes") is not None]
        lines.append(f"| {candidate_label(run)} | {show(perf.get('throughput_images_per_second'),2)} | {show(perf.get('batch_latency_ms_mean'),3)} | {show(perf.get('single_image_latency_ms_mean'),3)} | {show(max(peaks)/1024**2 if peaks else None,2)} | {show(run.get('load_unpack_and_transfer_seconds'),3)} | {run.get('actual_artifact_directory_bytes','not measured')} |")
    lines.extend(["", "## Storage accounting and code distributions", "",
        "File bytes include code payload, FP16 scales, dense untouched tensors, and header metadata. Per-tensor final code padding is already inside payload bytes; padding trits are counted separately and are never added twice. There is no extra byte alignment.","",
        "| Candidate | Code bytes | Scale bytes | Untouched bytes | Header bytes | Pad trits | Zero % | +1 % | -1 % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for run in candidates:
        artifact=run["artifact"]
        storage=artifact["storage"]
        total=artifact["statistics"]["ternarized_parameter_count"]
        percentages=[100*sum(layer[key] for layer in artifact["layers"])/total for key in ["zero_codes","positive_codes","negative_codes"]]
        lines.append(f"| {candidate_label(run)} | {storage['codes_bytes']:,} | {storage['scales_bytes']:,} | {storage['untouched_tensor_bytes']:,} | {storage['metadata_bytes_in_model_file']:,} | {storage['padding_ternary_digits']} | {' | '.join(show(p,3) for p in percentages)} |")
    calibrated=[r for r in records if r["kind"]=="calibration" and r["status"]=="captured"]
    activation=[r for r in evaluated if r.get("settings",{}).get("method")=="activation-aware"]
    lines.extend(["", "## Separate calibration status", ""])
    if calibrated:
        lines.append(f"Real strategy-C layer inputs were captured from separate CASIA training records; {len(activation)} activation-aware candidates have completed the same frozen verification protocol. The first fixed batch uses 128 calibration faces and reserves 64 distinct CASIA labels for diagnostics; see [ACTIVATION.md](ACTIVATION.md). The continuation uses 1,024 calibration faces, 128 new diagnostic faces, and joint residual-block reconstruction; see [BLOCKS.md](BLOCKS.md). Earlier diagnostic identities are excluded from the larger calibration set. Benchmark encoded files and decoded pixels are excluded across all retained versions. Content checks cannot prove transformed-image or benchmark-identity disjointness.")
    else:
        lines.append("Activation-aware capture and full-output reconstruction are implemented and tested with synthetic fixtures. No real calibration set has been captured, so strategy C has no measured verification result. A separate prealigned face set and completed provenance declarations are required; benchmark datasets are rejected. Content checks do not prove transformed-image or identity disjointness. See README.md and docs/QUANTIZATION.md.")
    distilled=[r for r in evaluated if r.get("settings",{}).get("method")=="embedding-distilled"]
    if distilled:
        lines.extend(["",f"The fixed embedding-refinement continuation has {len(distilled)} evaluated candidates at the same ternary coverage. The previously unused CALFW/CPLFW protocols have separate, freshly measured FP32 references and never choose optimizer settings or checkpoints; see [DISTILLATION.md](DISTILLATION.md). These two benchmarks share LFW identities and do not establish identity-disjoint generalization."])
    diagnostics=[r for r in records if r["kind"]=="reconstruction_diagnostics" and r["status"]=="verified"]
    if diagnostics:
        diagnostic=diagnostics[-1]
        rounding=diagnostic["dense_fp16_rounding_control"]
        lines.extend(["", "## Reconstruction diagnostics", "",
            f"Rounding all floating weights and buffers to FP16 and then computing in FP32 preserved the embeddings on {rounding['real_image_count']} real validation images: minimum cosine {show(rounding['cosine_min'],10)} and mean {show(rounding['cosine_mean'],10)}. This small implementation control is not a separate verification-accuracy benchmark and never chooses quantizer settings.","",
            "Independent re-quantization of the original first convolution, a residual projection, and the 12,845,056-weight final FC matched the packed loader's reconstructed weights bit for bit. Every exported tensor also passed a production code pack/unpack identity check. These checks support attributing the measured degradation to the ternary approximation rather than a packing mismatch or large FP16-only embedding change."])
    return lines


def main():
    by_id={}
    # Tracked evidence survives a clone without the ignored large run folders.
    # Prefer local complete records when present, without duplicating a run.
    for path in sorted((ROOT/"results/evidence").glob("*.json")):
        record=json.loads(path.read_text(encoding="utf-8"))
        if "run_id" in record and "kind" in record and isinstance(record.get("results"),list):
            record["source_record"]=str(path.relative_to(ROOT))
            record["local_run_path"]=None
            by_id[record["run_id"]]=record
    for path in sorted((ROOT/"results").glob("*/metrics.json")):
        record=json.loads(path.read_text(encoding="utf-8"))
        record["local_run_path"]=str(path.parent.relative_to(ROOT))
        record["source_record"]=str(path.relative_to(ROOT))
        by_id[record["run_id"]]=record
    records=[by_id[key] for key in sorted(by_id)]
    rows=[]
    for run in records:
        for result in run.get("results",[]):
            performance=result.get("performance",{})
            comparison=result.get("embedding_comparison",{})
            settings=run.get("settings",{})
            rows.append({"run_id":run["run_id"],"kind":run["kind"],"status":run["status"],
                         "label":candidate_label(run),"method":settings.get("method"),"scale":settings.get("scale"),"group_size":settings.get("group_size"),
                         "dataset":result["dataset"],"precision":result["precision"],
                         "accuracy_percent":result.get("accuracy_percent"),"std_percent":result.get("std_percent"),
                         "absolute_drop_percentage_points":result.get("absolute_drop_percentage_points"),
                         "relative_accuracy_retention_percent":result.get("relative_accuracy_retention_percent"),
                         "embedding_cosine_mean":comparison.get("cosine_mean"),"embedding_cosine_min":comparison.get("cosine_min"),
                         "embedding_dimension":result.get("embedding_dimension"),
                         "parameter_count":result.get("parameter_count"),"weight_file_size_bytes":result.get("weight_file_size_bytes"),
                         "ternarized_parameter_count":result.get("ternarized_parameter_count"),"ternarized_parameter_percent":result.get("ternarized_parameter_percent"),
                         "theoretical_code_bits_per_ternary_weight":result.get("theoretical_code_bits_per_ternary_weight"),
                         "actual_codes_and_scales_bits_per_ternary_weight":result.get("actual_codes_and_scales_bits_per_ternary_weight"),
                         "bits_per_parameter":result.get("actual_weight_file_bits_per_parameter"),
                         "actual_artifact_directory_bytes":result.get("actual_artifact_directory_bytes"),"actual_artifact_bits_per_parameter":result.get("actual_artifact_bits_per_parameter"),
                         "success_target":run.get("success_target"),
                         "throughput_images_per_second":performance.get("throughput_images_per_second"),
                         "batch_latency_ms":performance.get("batch_latency_ms_mean"),
                         "single_image_latency_ms":performance.get("single_image_latency_ms_mean"),
                         "peak_allocated_vram_bytes":result.get("peak_evaluation_vram_bytes")})
    save_json(ROOT/"results/summary.json",{"runs":records,"rows":rows})
    fields=list(rows[0]) if rows else ["run_id","kind","status","dataset","precision","accuracy_percent"]
    with (ROOT/"results/summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fields)
        writer.writeheader()
        writer.writerows(rows)
    summary=["# Measured research results","","Missing measurements remain empty in CSV/JSON. Published model-zoo numbers are not locally measured results.","",
             "| Run | Status | Dataset | Precision | Accuracy % | Fold std % |","| --- | --- | --- | --- | ---: | ---: |"]
    for row in rows:
        summary.append(f"| {row['run_id']} | {row['status']} | {row['dataset']} | {row['precision']} | {show(row['accuracy_percent'])} | {show(row['std_percent'])} |")
    summary.extend(render_candidates(records))
    summary.extend(["",f"Recorded runs: {len(records)}. Full results are in results/summary.json and results/summary.csv."])
    (ROOT/"RESULTS.md").write_text("\n".join(summary)+"\n",encoding="utf-8")
    manifest_path=ROOT/"results/evidence/checkpoint_manifest.json"
    if not manifest_path.exists():
        print("No checkpoint manifest; summary saved without inventing baseline values.")
        return
    manifest=json.loads(manifest_path.read_text())
    status_path=ROOT/"results/evidence/baseline_status.json"
    baseline=json.loads(status_path.read_text()) if status_path.exists() else {}
    validation_path=ROOT/"results/evidence/conversion_validation.json"
    validation=json.loads(validation_path.read_text()) if validation_path.exists() else {}
    baseline_config=json.loads((ROOT/"configs/baseline.json").read_text())
    data_path=ROOT/baseline_config["benchmarks"]/"manifest.json"
    data=baseline.get("datasets") or (json.loads(data_path.read_text()) if data_path.exists() else {})
    source=manifest["source"]
    lines=["# Exact-checkpoint R100 baseline","",f"Status: **{baseline.get('status','prepared; not benchmarked')}**. Quantization gate: **{'passed' if baseline.get('quantization_gate_passed') else 'not passed'}**.","",
           "## Checkpoint and implementation","",f"Selected model: `{source['id']}`. Backbone: R100; training dataset stated by InsightFace: MS1MV2. Original serialization: MXNet symbol JSON and NDArray parameters.","",
           f"[First-party model source]({source['source_url']}); [pinned official model zoo]({source['source_page']}). Source revision: `{source['model_zoo_revision']}`.","",
           "InsightFace pretrained weights are for **non-commercial research only**. Source-code MIT licensing does not grant commercial weight rights.","",
           "| Artifact | SHA256 |","| --- | --- |",f"| Original archive | `{source['archive_sha256']}` |",
           f"| Original model-0000.params | `{source['sha256']}` |",f"| Original model-symbol.json | `{source['symbol_sha256']}` |",
           f"| Converted model.safetensors | `{manifest['files']['model.safetensors']['sha256']}` |","",
           f"Parameters: **{manifest['counts']['parameter_count']:,}** (including fixed final BN gamma); output dimension: **512**. Converted FP32 weight file: **{manifest['files']['model.safetensors']['size_bytes']:,} bytes**. This contains float weights plus BN buffers and serialization metadata; it is not a compressed model.","",
           "The official PyTorch iresnet100 topology is `[3,13,30,3]`. The legacy adapter preserves eps=2e-5 and `(RGB-127.5)/128` inside forward. It takes aligned 112x112 RGB pixels in [0,255]. All 771 original arrays are explicitly mapped, without BN folding. The final BN gamma remains fixed. Decoder caches preserve original MXNet pixels.","",
           "## Numerical validation","",f"Passed: **{validation.get('passed',False)}**; real aligned images compared: **{validation.get('real_image_count',0)}**.",
           f"Minimum embedding cosine: **{show(validation.get('cosine_min'),12)}**; mean cosine: **{show(validation.get('cosine_mean'),12)}**; maximum relative raw-output L2 error: **{show(validation.get('relative_l2_max'),9)}**.","",
           "Acceptance requires minimum cosine >=0.99999 and maximum relative L2 error <=0.001, comparing the original saved MXNet graph on CPU against converted PyTorch FP32. Validation images are used only for conversion checks, never quantizer calibration.","",
           "## Locally measured verification","","Accuracy and std are percent; std is population std across ten fixed folds. Raw original+flip embeddings are summed before normalization. Each fold's threshold is chosen only on its nine training folds. No PCA.","",
           "| Dataset | Precision | Accuracy % | Fold std % | Parameters | Weight file bytes | Embedding dim |","| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for result in baseline.get("results",[]):
        lines.append(f"| {result['dataset']} | {result['precision']} | {show(result['accuracy_percent'])} | {show(result['std_percent'])} | {result['parameter_count']:,} | {result['weight_file_size_bytes']:,} | {result['embedding_dimension']} |")
    if not baseline.get("results"):
        for name in ["lfw","cfp_fp","agedb_30"]:
            lines.append(f"| {name} | FP32/BF16 prepared | not measured | not measured | {manifest['counts']['parameter_count']:,} | {manifest['files']['model.safetensors']['size_bytes']:,} | 512 (architecture) |")
    lines.extend(["","| Precision | Batch | Images/sec | Batch latency ms | Single latency ms | Peak eval VRAM MiB |","| --- | ---: | ---: | ---: | ---: | ---: |"])
    seen=set()
    for result in baseline.get("results",[]):
        precision=result["precision"]
        if precision in seen:
            continue
        seen.add(precision)
        performance=result["performance"]
        peak=max(r.get("peak_evaluation_vram_bytes",0) or 0 for r in baseline["results"] if r["precision"]==precision)
        lines.append(f"| {precision} | {performance['batch_size']} | {show(performance['throughput_images_per_second'],2)} | {show(performance['batch_latency_ms_mean'],3)} | {show(performance['single_image_latency_ms_mean'],3)} | {show(peak/1024**2,2)} |")
    lines.extend(["","Timing is synchronized, forward-only on resident real input images, without decoding, transfers, or flip augmentation. Batch-one latency is measured separately. FP32 uses TF32 disabled. BF16 uses autocast with FP32 weights; its serialized size is therefore the same. VRAM is PyTorch allocated memory, including the model, rather than whole-machine GPU usage.","",
                  "## Benchmark provenance","",f"Evaluation bins come from the official InsightFace **{data.get('container_dataset','unknown')} container**, [source archive]({data.get('source_url',source['source_page'])}). This container supplies evaluation data only; the checkpoint is still the selected **MS1MV2 R100**.","",
                  "| Dataset file | Pair count | SHA256 |","| --- | ---: | --- |"])
    for name,info in data.get("files",{}).items():
        lines.append(f"| {name} | {info['expected_pairs']} | `{info['sha256']}` |")
    lines.extend(["",f"Downloaded archive byte ranges: {data.get('network_bytes_fetched','not recorded')}; full container size: {data.get('container_size_bytes','not recorded')} bytes. ZIP CRC and extracted-file SHA256 are checked. The entire training archive's SHA256 is unavailable because it was not downloaded; no training images were extracted.","",
                  "A full MS1MV2 archive request initially returned a Drive quota error. Standard bounded HTTP range requests retrieved only its evaluation entries. An earlier attempt using the official CASIA container exposed a different CFP-FP image version: 96.3286% FP32 accuracy. Its LFW and AgeDB bins have the same hashes as MS1MV2. CFP-FP labels match, but all 200 sampled decoded images differ; channel reversal does not explain the pixel differences. The older run remains recorded and is excluded from the quantization gate. The matching MS1MV2 bins are selected and locked by provenance; the model and protocol were unchanged.","",
                  "## Reproducibility and blockers","",f"Run: `{baseline.get('run_id','not run')}`. Complete environment, random seed, dependencies, GPU/CUDA versions, settings, folds, dataset hashes and timing are recorded in each run's metrics.json and the small results/evidence records."])
    if baseline.get("diagnostic_hold"):
        lines.extend(["",f"Diagnostic hold: {baseline['diagnostic_hold']}"])
    elif baseline.get("error"):
        lines.extend(["",f"Blocker: `{baseline['error']}`. Quantization has not been authorized by the baseline gate."])
    else:
        lines.extend(["","Core baseline blockers: none." if baseline.get("quantization_gate_passed") else "Baseline has not been measured yet; quantization remains gated."])
    lines.extend(["","Published LFW/CFP-FP/AgeDB/MegaFace reference numbers remain in configs/model.json and were not substituted for measurements. MegaFace and IJB-C have not been evaluated. Activation-aware runs use separately sourced training faces; see ACTIVATION.md for the recorded calibration split and exclusion checks.","",
                  "Run the commands in README.md to reproduce. No source benchmark data, checkpoints or embedding arrays are committed."])
    (ROOT/"BASELINE.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Saved {ROOT/'BASELINE.md'}, {ROOT/'RESULTS.md'} and results/summary.csv/json")


if __name__ == "__main__":
    main()

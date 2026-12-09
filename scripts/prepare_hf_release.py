"""Assemble an allowlisted, hash-locked Hugging Face model release."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import uuid
import zipfile

from _bootstrap import ROOT
from ternary_arcface.utils import save_json, sha256
from hf_release_privacy import (SECRET_PATTERN, clean_packed_metadata, digest,
                               inference_header_digest, packed_parts,
                               sanitized_file, assert_public_safe, scan_release)

REPO_ID = "shlummi/arcface-r100-ternary"
MODEL_SHA256 = "13e24424f36b06c09bc4f0c42c0572fa943bc4cb47ad2073b93f12819d4e28d1"
MODEL_PAYLOAD_SHA256 = "9511845a3282c023a37dafeda77603381e06610094136d2d7d075051d2d57063"
INFERENCE_HEADER_SHA256 = "7b4c30683ad8f2768c54bdbf1b49ce45f08f1b9fb9a9341ec8fbcf367b510c87"
LABEL = "distill_codes_g64"
VERSION = "0.3.0"
WHEEL = f"ternary_arcface_inference-{VERSION}-py3-none-any.whl"
INFERENCE_FILES = [
    "__init__.py", "hub.py", "utils.py",
    "model/__init__.py", "model/iresnet.py", "model/legacy.py", "model/checkpoint.py",
    "packing/__init__.py", "packing/artifact.py", "packing/codes.py",
    "quant/__init__.py", "quant/methods.py",
    "runtime/__init__.py", "runtime/cuda.py", "runtime/model.py", "runtime/packed.cu",
    "runtime/blas.py", "runtime/fast.py",
]


def release_inventory(path):
    return {p.relative_to(path).as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted(path.rglob("*"))
            if p.is_file() and p.relative_to(path).as_posix() != "release.json"}


def verify_inventory(path):
    release = json.loads((path / "release.json").read_text(encoding="utf-8"))
    if release_inventory(path) != release["files"]:
        raise ValueError("Release inventory changed or includes unexpected files")
    model_sha = release["files"]["model.tarc"]["sha256"]
    if model_sha != release.get("model_sha256"):
        raise ValueError("Release model hash disagrees with inventory")
    if "privacy_cleanup" not in release:
        if model_sha != MODEL_SHA256:
            raise ValueError("Release is not the frozen selected checkpoint")
        return release
    proof = release["privacy_cleanup"]
    header, payload = packed_parts(path / "model.tarc")
    if (proof.get("source_model_sha256") != MODEL_SHA256 or
            proof.get("released_model_sha256") != model_sha or
            digest(payload) != MODEL_PAYLOAD_SHA256 or
            proof.get("tensor_payload_sha256") != MODEL_PAYLOAD_SHA256 or
            proof.get("tensor_payload_bytes") != len(payload) or
            inference_header_digest(header) != INFERENCE_HEADER_SHA256 or
            proof.get("inference_header_sha256") != INFERENCE_HEADER_SHA256 or
            proof.get("tensor_payload_byte_identical") is not True):
        raise ValueError("Privacy cleanup changed the frozen model payload or architecture")
    for name, key in [("manifest.json", "file_sha256"), ("config.json", "model_sha256"), ("evaluation.json", "model_sha256")]:
        if json.loads((path / name).read_text())[key] != model_sha:
            raise ValueError("Release metadata describes a different packed file")
    scan_release(path)
    return release


def select_evidence(manifest):
    records = json.loads((ROOT / "results/summary.json").read_text())["runs"]
    selected = next(r for r in records if r.get("label") == LABEL and r["kind"] == "ternary" and r["status"] == "evaluated")
    if selected["artifact"]["file_sha256"] != MODEL_SHA256:
        raise ValueError("Measured record describes a different checkpoint")
    baseline = json.loads((ROOT / "results/evidence/baseline_status.json").read_text())
    base = {r["dataset"]: r for r in baseline["results"] if r["precision"] == "fp32"}
    fresh_runs = [r for r in records if r["kind"] == "fresh_benchmark" and r["status"] == "evaluated"]
    fresh = {(row["dataset"], row["model_label"]): row for run in fresh_runs for row in run["results"]}
    fresh_lock = json.loads((ROOT / "results/evidence/fresh_benchmark_lock.json").read_text())
    keys = ["dataset", "accuracy_percent", "std_percent", "pair_count", "fold_count", "folds",
            "protocol", "distance", "threshold_grid", "std_definition"]
    rows = []
    for name in ["lfw", "cfp_fp", "agedb_30", "calfw", "cplfw"]:
        original = base[name] if name in base else fresh[(name, "fp32")]
        ternary = next(r for r in selected["results"] if r["dataset"] == name) if name in base else fresh[(name, LABEL)]
        if name not in base and ternary["model_sha256"] != MODEL_SHA256:
            raise ValueError("Fresh evaluation describes a different checkpoint")
        dataset_hash = manifest["source"]["dataset_sha256"][name] if name in base else fresh_lock["files"][name + ".bin"]["sha256"]
        rows.append({"dataset": name, "dataset_bin_sha256": dataset_hash,
                     "fp32": {k: original[k] for k in keys if k in original},
                     "ternary": {k: ternary[k] for k in keys if k in ternary},
                     "drop_percentage_points": original["accuracy_percent"] - ternary["accuracy_percent"]})
    return {"model_sha256": MODEL_SHA256, "model_label": LABEL, "results": rows,
            "original_benchmark_run": selected["run_id"],
            "fresh_benchmark_runs": [r["run_id"] for r in fresh_runs],
            "baseline_run": baseline["run_id"], "flip_test": True,
            "decoder": "Original MXNet RGB uint8 caches",
            "embedding_rule": "sum raw original+flip outputs in float64, then L2-normalize",
            "fresh_benchmarks_share_lfw_identities": True,
            "benchmarks_used_for_compression_fitting": False,
            "performance": selected["results"][0]["performance"],
            "storage": manifest["storage"], "statistics": manifest["statistics"]}


def research_snapshot(output):
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT).decode("utf-8").split("\0")
    prefixes = ("src/", "scripts/", "tests/", "configs/", "docs/",
                "results/evidence/", "release_templates/")
    allowed_suffixes = {".py", ".cu", ".json", ".toml", ".md", ".txt", ".xml", ".svg", ".png", ".ps1"}
    members = {}
    sanitized_members = {}
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(set(names)):
            if not name:
                continue
            path = ROOT / name
            if not path.is_file() or (path.suffix not in allowed_suffixes and name != "LICENSE-CODE"):
                continue
            if not name.startswith(prefixes) and not ("/" not in name and (path.suffix in {".md", ".txt", ".toml"} or name == "LICENSE-CODE")):
                continue
            original = path.read_bytes()
            payload = sanitized_file(original, name)
            assert_public_safe(payload, name)
            member = "ternary-arcface/" + name
            entry = zipfile.ZipInfo(member, date_time=(2026, 10, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, payload)
            members[member] = digest(payload)
            if payload != original:
                sanitized_members[member] = {"original_sha256": digest(original), "published_sha256": digest(payload)}
    return members, sanitized_members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "releases/huggingface/arcface-r100-ternary")
    parser.add_argument("--build-python", default=shutil.which("python"))
    parser.add_argument("--runtime-evidence", type=Path, required=True,
                        help="Complete five-benchmark packed-runtime evidence from the current source")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Choose a fresh release directory; existing outputs are retained")
    artifact = ROOT / "checkpoints/distill_codes_g64_20261001"
    manifest = json.loads((artifact / "manifest.json").read_text())
    if sha256(artifact / "model.tarc") != MODEL_SHA256 or manifest["file_sha256"] != MODEL_SHA256:
        raise ValueError("Frozen artifact changed")
    output.mkdir(parents=True)
    template = ROOT / "release_templates/huggingface"
    manifest, privacy_proof = clean_packed_metadata(artifact, output)
    model_sha = manifest["file_sha256"]
    if (privacy_proof["tensor_payload_sha256"] != MODEL_PAYLOAD_SHA256 or
            privacy_proof["inference_header_sha256"] != INFERENCE_HEADER_SHA256):
        raise ValueError("Frozen tensor bytes or architecture changed")
    runtime = json.loads(args.runtime_evidence.read_text(encoding="utf-8"))
    if (runtime.get("status") != "evaluated" or runtime.get("model_sha256") != model_sha or
            runtime.get("model_weights_changed") is not False or
            runtime.get("benchmarks_used_for_fitting_or_setting_selection") is not False or
            runtime["runtime"]["full_weight_shadows"] is not False or
            runtime["runtime"]["activation_precision"] != "mixed-fp16" or
            runtime.get("predeclared_accuracy_tolerance_passed") is not True or
            {row["dataset"] for row in runtime["results"]} != {"lfw", "cfp_fp", "agedb_30", "calfw", "cplfw"}):
        raise ValueError("Runtime evidence is incomplete or describes another model/backend")
    if any(sha256(ROOT / name) != value for name, value in runtime["source_file_sha256"].items()):
        raise ValueError("Runtime source changed after evaluation")
    (output / "runtime.json").write_bytes(sanitized_file(args.runtime_evidence.read_bytes(), "runtime.json"))
    for name in ["pyproject.toml", "LICENSE", "LICENSE-CODE", "example.py"]:
        shutil.copy2(template / name, output / name)
    shutil.copy2(ROOT / "THIRD_PARTY_NOTICES.md", output / "THIRD_PARTY_NOTICES.md")
    for name in INFERENCE_FILES:
        target = output / "src/ternary_arcface" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "src/ternary_arcface" / name, target)
    evidence = select_evidence(manifest)
    evidence["evaluated_research_model_sha256"] = MODEL_SHA256
    evidence["model_sha256"] = model_sha
    evidence["release_equivalence"] = privacy_proof
    save_json(output / "evaluation.json", evidence)
    config = {
        "model_type": "ternary_arcface", "architecture": manifest["architecture"],
        "architectures": ["TernaryArcFace"], "packed_format": "TARC0001",
        "model_sha256": model_sha, "group_size": 64, "packing": "base3",
        "embedding_dimension": 512, "inference_dtype": "float32",
        "input": {"shape": ["N", 3, 112, 112], "color": "RGB", "range": [0, 255],
                  "already_aligned": True, "normalization": "inside model: (pixels-127.5)/128"},
        "default_embedding": {"flip_test": True, "sum_and_normalize_dtype": "float64"},
        "inference_backends": {"default": "unpacked", "packed-cuda": {"activation_precision": "split",
                               "weight_shadows": False}, "packed-cuda-fast": {"activation_precision": "mixed-fp16",
                               "weight_shadows": False, "temporary_fp16_layer_decode": True,
                               "cuda_graph_cached_shapes_max": 1, "validation": "runtime.json"}},
        "original_model": json.loads((ROOT / "configs/model.json").read_text()),
    }
    save_json(output / "config.json", config)
    labels = {"lfw": "LFW", "cfp_fp": "CFP-FP", "agedb_30": "AgeDB-30", "calfw": "CALFW", "cplfw": "CPLFW"}
    table = []
    for row in evidence["results"]:
        a, b = row["fp32"], row["ternary"]
        table.append(f"| {labels[row['dataset']]} | {a['accuracy_percent']:.4f} ± {a['std_percent']:.4f} | "
                     f"{b['accuracy_percent']:.4f} ± {b['std_percent']:.4f} | {row['drop_percentage_points']:.4f} |")
    stats = manifest["statistics"]
    storage = [
        ("Total model parameters", f"{stats['parameter_count']:,}"),
        ("Ternary parameters", f"{stats['ternarized_parameter_count']:,} ({stats['ternarized_parameter_percent']:.4f}%)"),
        ("Packed model file", f"{stats['actual_model_file_size_bytes']:,} bytes"),
        ("Exact converted FP32 model", "260,988,528 bytes"),
        ("Codes + FP16 scales per ternary weight", f"{stats['actual_codes_and_scales_bits_per_ternary_weight']:.6f} bits"),
        ("Entire model file per model parameter", f"{stats['actual_model_file_bits_per_parameter']:.6f} bits"),
        ("SHA256 of model.tarc", model_sha),
    ]
    card = (template / "README.md").read_text(encoding="utf-8")
    card = card.replace("@@BENCHMARK_TABLE@@", "\n".join(table))
    card = card.replace("@@STORAGE_TABLE@@", "\n".join(f"| {k} | {v} |" for k, v in storage))
    old, accurate, packed = runtime["unpacked_performance"], runtime["packed_performance"], runtime["fast_performance"]
    runtime_table = ["| Resident model tensors | "
                     f"{old['resident_model_storage']['total_bytes'] / 1e6:.2f} MB | "
                     f"{accurate['resident_model_storage']['total_bytes'] / 1e6:.2f} MB | "
                     f"{packed['resident_model_storage']['total_bytes'] / 1e6:.2f} MB |"]
    for a, middle, b in zip(old["rows"], accurate["rows"], packed["rows"]):
        batch = a["batch_size"]
        if batch != b["batch_size"]:
            raise ValueError("Runtime measurements use different batches")
        runtime_table.append(f"| Peak allocated GPU bytes including capture, batch {batch} | {a['peak_allocated_gpu_bytes'] / 1e6:.2f} MB | {middle['peak_allocated_gpu_bytes'] / 1e6:.2f} MB | {b['peak_allocated_gpu_bytes'] / 1e6:.2f} MB |")
        runtime_table.append(f"| Peak reserved GPU bytes after warmup, batch {batch} | {a['peak_reserved_gpu_bytes'] / 1e6:.2f} MB | {middle['peak_reserved_gpu_bytes'] / 1e6:.2f} MB | {b['peak_reserved_gpu_bytes'] / 1e6:.2f} MB |")
        runtime_table.append(f"| Forward latency, batch {batch} | {a['synchronized_latency_ms_mean']:.2f} ms | {middle['synchronized_latency_ms_mean']:.2f} ms | {b['synchronized_latency_ms_mean']:.2f} ms |")
    card = card.replace("@@RUNTIME_TABLE@@", "\n".join(runtime_table))
    runtime_accuracy = [f"| {labels[row['dataset']]} | {row['published_unpacked_ternary_accuracy_percent']:.4f} | {row['accuracy_percent']:.4f} |"
                        for row in runtime["results"]]
    card = card.replace("@@RUNTIME_ACCURACY_TABLE@@", "\n".join(runtime_accuracy))
    (output / "README.md").write_text(card, encoding="utf-8")
    # Build outside the upload folder, so no build cache/egg-info is published.
    stage = ROOT / ".tmp" / ("hf-wheel-" + uuid.uuid4().hex[:8])
    stage.mkdir(parents=True)
    for name in ["pyproject.toml", "README.md", "LICENSE", "LICENSE-CODE", "THIRD_PARTY_NOTICES.md"]:
        shutil.copy2(output / name, stage / name)
    shutil.copytree(output / "src", stage / "src")
    wheel_dir = stage / "wheel"
    subprocess.run([args.build_python, "-m", "pip", "--disable-pip-version-check",
                    "wheel", "--no-deps", "--no-build-isolation", "--no-cache-dir", "--no-index",
                    "--wheel-dir", str(wheel_dir), str(stage)], check=True)
    shutil.copy2(wheel_dir / WHEEL, output / WHEEL)
    members, sanitized_members = research_snapshot(output / "research-source.zip")
    (output / ".gitattributes").write_text(
        "*.tarc filter=lfs diff=lfs merge=lfs -text\n*.whl filter=lfs diff=lfs merge=lfs -text\n"
        "*.zip filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")
    release = {"release_version": VERSION, "repo_id": REPO_ID, "model_sha256": model_sha,
               "privacy_cleanup": privacy_proof, "research_source_sanitized_members": sanitized_members,
               "model_label": LABEL, "research_git_base_commit": subprocess.check_output(
                   ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "research_source_members": members, "files": release_inventory(output)}
    if sum(item["bytes"] for item in release["files"].values()) > 64 * 1024**2:
        raise ValueError("Release exceeds its bounded 64 MiB upload budget")
    save_json(output / "release.json", release)
    privacy_scan = scan_release(output)
    verify_inventory(output)
    print(json.dumps({"release": str(output), "files": len(release["files"]) + 1,
                      "bytes": sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
                      "model_sha256": model_sha, "privacy_scan": privacy_scan,
                      "sanitized_research_files": len(sanitized_members)}, indent=2))


if __name__ == "__main__":
    main()

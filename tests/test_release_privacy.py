import io
import json
from pathlib import Path
import struct
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hf_release_privacy as privacy
import prepare_hf_release as release


def private_path():
    return "C:" + "\\Users\\" + "example-account" + "\\workspace\\data\\benchmarks"


def test_sanitizer_keeps_repo_relative_paths_and_numeric_evidence():
    root = private_path().rsplit("\\data", 1)[0]
    original = {"directory": private_path(), "score": 99.78333333333333, "hash": "a" * 64,
                "folds": [1, 2, 3], "nested": {"path": private_path()}}
    cleaned = privacy.sanitize_object(original, root=root, home="unused-home", hostname="unused-host")
    assert cleaned["directory"] == ".\\data\\benchmarks"
    assert cleaned["nested"]["path"] == cleaned["directory"]
    assert {key: cleaned[key] for key in ["score", "hash", "folds"]} == {key: original[key] for key in ["score", "hash", "folds"]}
    assert original["directory"] == private_path()


def test_sanitizer_cleans_json_escaped_paths_and_xml_hostname():
    text = json.dumps({"traceback": private_path()})
    cleaned = privacy.sanitize_text(text, root=private_path().rsplit("\\data", 1)[0], home="unused-home", hostname="unused-host")
    assert "example-account" not in cleaned
    hostname = "DESKTOP" + "-ABC1234"
    xml = f'<testsuite hostname="{hostname}" tests="105" failures="0"/>'
    assert privacy.sanitize_text(xml, hostname="unused-host") == '<testsuite hostname="local-host" tests="105" failures="0"/>'


def test_guard_rejects_unknown_home_path():
    with pytest.raises(ValueError, match="identifier"):
        privacy.assert_public_safe(private_path().encode(), "report.json")


def test_guard_inspects_wheel_nested_in_research_archive(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as wheel:
        wheel.writestr("package/METADATA", private_path())
    with zipfile.ZipFile(tmp_path / "research.zip", "w") as archive:
        archive.writestr("nested.whl", inner.getvalue())
    with pytest.raises(ValueError, match="nested.whl!package/METADATA"):
        privacy.scan_release(tmp_path)


def synthetic_artifact(tmp_path):
    source, target = tmp_path / "original", tmp_path / "clean"
    source.mkdir()
    target.mkdir()
    header = {"format_version": 1, "architecture": "test", "counts": {"parameter_count": 4},
              "tensors": {"weight": {"kind": "dense", "offset": 0, "bytes": 4}},
              "source": {}, "settings": {"directory": private_path()}}
    encoded, payload = privacy.canonical(header), b"\x00\x01\x02\x03"
    packed = b"TARC0001" + struct.pack("<Q", len(encoded)) + encoded + payload
    (source / "model.tarc").write_bytes(packed)
    manifest = {"format_version": 1, "architecture": "test", "source": {}, "settings": header["settings"],
                "file_sha256": privacy.digest(packed), "storage": {"metadata_bytes_in_model_file": 16 + len(encoded)},
                "statistics": {"parameter_count": 4, "actual_model_file_size_bytes": len(packed), "actual_model_file_bits_per_parameter": len(packed) * 2}}
    (source / "manifest.json").write_text(json.dumps(manifest))
    return source, target, header, payload


def test_metadata_cleanup_preserves_all_tensor_bytes_and_original_files(tmp_path):
    source, target, header, payload = synthetic_artifact(tmp_path)
    original = {path.name: path.read_bytes() for path in source.iterdir()}
    manifest, proof = privacy.clean_packed_metadata(source, target)
    cleaned_header, cleaned_payload = privacy.packed_parts(target / "model.tarc")
    assert cleaned_payload == payload
    assert cleaned_header["tensors"] == header["tensors"]
    assert cleaned_header["settings"] == manifest["settings"]
    assert proof["tensor_payload_byte_identical"] is True
    assert manifest["statistics"]["actual_model_file_size_bytes"] == (target / "model.tarc").stat().st_size
    assert original == {path.name: path.read_bytes() for path in source.iterdir()}
    privacy.scan_release(target)


def test_reinventoried_payload_tampering_is_rejected(tmp_path, monkeypatch):
    source, target, header, payload = synthetic_artifact(tmp_path)
    manifest, proof = privacy.clean_packed_metadata(source, target)
    monkeypatch.setattr(release, "MODEL_SHA256", proof["source_model_sha256"])
    monkeypatch.setattr(release, "MODEL_PAYLOAD_SHA256", privacy.digest(payload))
    monkeypatch.setattr(release, "INFERENCE_HEADER_SHA256", privacy.inference_header_digest(header))
    model = target / "model.tarc"
    model.write_bytes(model.read_bytes()[:-1] + b"\x04")
    new_sha = release.sha256(model)
    proof["released_model_sha256"] = new_sha
    record = {"model_sha256": new_sha, "privacy_cleanup": proof, "files": release.release_inventory(target)}
    (target / "release.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="payload or architecture"):
        release.verify_inventory(target)


def test_reinventoried_descriptor_tampering_is_rejected(tmp_path, monkeypatch):
    source, target, header, payload = synthetic_artifact(tmp_path)
    manifest, proof = privacy.clean_packed_metadata(source, target)
    monkeypatch.setattr(release, "MODEL_SHA256", proof["source_model_sha256"])
    monkeypatch.setattr(release, "MODEL_PAYLOAD_SHA256", privacy.digest(payload))
    monkeypatch.setattr(release, "INFERENCE_HEADER_SHA256", privacy.inference_header_digest(header))
    cleaned_header, _ = privacy.packed_parts(target / "model.tarc")
    cleaned_header["tensors"]["weight"]["offset"] = 1
    encoded = privacy.canonical(cleaned_header)
    model = target / "model.tarc"
    model.write_bytes(b"TARC0001" + struct.pack("<Q", len(encoded)) + encoded + payload)
    new_sha = release.sha256(model)
    proof["released_model_sha256"] = new_sha
    record = {"model_sha256": new_sha, "privacy_cleanup": proof, "files": release.release_inventory(target)}
    (target / "release.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="payload or architecture"):
        release.verify_inventory(target)

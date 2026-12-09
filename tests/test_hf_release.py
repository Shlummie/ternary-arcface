import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_hf_release as release


def fixture(path, monkeypatch):
    (path / "model.tarc").write_bytes(b"test packed payload")
    monkeypatch.setattr(release, "MODEL_SHA256", release.sha256(path / "model.tarc"))
    (path / "release.json").write_text(json.dumps({"model_sha256": release.MODEL_SHA256, "files": release.release_inventory(path)}))


def test_release_inventory_detects_modified_model(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    release.verify_inventory(tmp_path)
    (tmp_path / "model.tarc").write_bytes(b"modified")
    with pytest.raises(ValueError, match="inventory"):
        release.verify_inventory(tmp_path)


def test_release_inventory_rejects_unexpected_nested_release_file(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    extra = tmp_path / "unreviewed/release.json"
    extra.parent.mkdir()
    extra.write_text("{}")
    with pytest.raises(ValueError, match="inventory"):
        release.verify_inventory(tmp_path)


def test_snapshot_credential_scan_catches_tokens_and_private_keys():
    assert release.SECRET_PATTERN.search(b"hf_" + b"a" * 30)
    assert release.SECRET_PATTERN.search(b"-----BEGIN " + b"OPENSSH PRIVATE KEY-----")
    assert not release.SECRET_PATTERN.search(b"hf auth login; use HF_TOKEN locally")

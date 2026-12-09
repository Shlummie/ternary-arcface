import json
import sys
import types

import numpy as np
import pytest
import torch
from torch import nn

from ternary_arcface import hub


class FeatureFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.ones(()))

    def forward(self, pixels):
        # Distinct original and flipped features expose incorrect normalization.
        return torch.stack((pixels[:, 0, 0, 0] + 1,
                            pixels[:, 0, 0, -1] + 3), dim=1) * self.anchor


def test_aligned_rgb_keeps_channel_order_raw_pixels_and_negative_stride():
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    image[0, -1] = [17, 61, 233]
    tensor = hub.aligned_rgb_tensor(image[:, ::-1])
    assert tensor.dtype == torch.uint8 and tuple(tensor.shape) == (3, 112, 112)
    assert tensor[:, 0, 0].tolist() == [17, 61, 233]


@pytest.mark.parametrize("image", [
    np.zeros((224, 224, 3), dtype=np.uint8),
    np.zeros((112, 112, 3), dtype=np.float32),
    np.zeros((112, 112), dtype=np.uint8),
])
def test_preprocessing_rejects_unaligned_or_normalized_arrays(image):
    with pytest.raises(ValueError, match="aligned"):
        hub.aligned_rgb_tensor(image)


def test_embed_sums_raw_views_in_float64_before_normalizing():
    model = hub.TernaryArcFace(FeatureFixture(), {}).eval()
    pixels = torch.zeros(1, 3, 112, 112)
    pixels[0, 0, 0, -1] = 10
    expected = torch.tensor([[12.0, 16.0]], dtype=torch.float64)
    expected /= expected.norm(dim=1, keepdim=True)
    torch.testing.assert_close(model.embed(pixels), expected, rtol=0, atol=0)
    original = torch.tensor([[1.0, 13.0]], dtype=torch.float64)
    original /= original.norm(dim=1, keepdim=True)
    torch.testing.assert_close(model.embed(pixels, flip=False), original, rtol=0, atol=0)


@pytest.mark.parametrize("pixels", [
    torch.zeros(0, 3, 112, 112),
    torch.zeros(1, 3, 224, 224),
    torch.full((1, 3, 112, 112), float("nan")),
    torch.full((1, 3, 112, 112), -1.0),
    torch.full((1, 3, 112, 112), 256.0),
])
def test_embed_rejects_invalid_pixels(pixels):
    with pytest.raises(ValueError):
        hub.TernaryArcFace(FeatureFixture(), {}).eval().embed(pixels)


def test_embed_does_not_update_training_batchnorm_state():
    model = hub.TernaryArcFace(FeatureFixture(), {})
    with pytest.raises(ValueError, match="eval"):
        model.embed(torch.zeros(1, 3, 112, 112))


def release_fixture(path):
    path.mkdir()
    config = {"architecture": hub.LegacyR100.architecture_id,
              "packed_format": "TARC0001", "model_sha256": "locked"}
    (path / "config.json").write_text(json.dumps(config))
    (path / "manifest.json").write_text(json.dumps({"file_sha256": "locked"}))
    return config


def test_local_loading_binds_config_to_manifest(tmp_path, monkeypatch):
    path = tmp_path / "release"
    config = release_fixture(path)
    monkeypatch.setattr(hub, "load_ternary_model",
                        lambda location, device: (FeatureFixture(), {"verified": True}, 0))
    model = hub.TernaryArcFace.from_pretrained(path)
    assert not model.training and not next(model.parameters()).requires_grad
    config["model_sha256"] = "different"
    (path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="hashes disagree"):
        hub.TernaryArcFace.from_pretrained(path)


def test_hub_loading_uses_one_snapshot_and_forwards_revision_offline_options(tmp_path, monkeypatch):
    path = tmp_path / "snapshot"
    release_fixture(path)
    received = {}
    def download(**kwargs):
        received.update(kwargs)
        return str(path)
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(snapshot_download=download))
    monkeypatch.setattr(hub, "load_ternary_model",
                        lambda location, device: (FeatureFixture(), {}, 0))
    hub.TernaryArcFace.from_pretrained("shlummi/arcface-r100-ternary", revision="a" * 40,
                                     local_files_only=True, cache_dir=str(tmp_path), token=False)
    assert received["revision"] == "a" * 40 and received["local_files_only"]
    assert received["token"] is False
    assert received["allow_patterns"] == ["config.json", "manifest.json", "model.tarc"]

from pathlib import Path
import json
import numpy as np
import pytest
import torch
from torch import nn
from safetensors.torch import save_file
from ternary_arcface.model.legacy import LegacyR100
from ternary_arcface.model.checkpoint import verify_artifact, load_checkpoint
from ternary_arcface.utils import parameter_counts, effective_bits, sha256

ROOT = Path(__file__).resolve().parents[1]


def test_r100_exact_topology_parameter_count_and_legacy_eps():
    model = LegacyR100()
    assert [len(getattr(model,f"layer{i}")) for i in range(1,5)] == [3,13,30,3]
    assert parameter_counts(model)["parameter_count"] == 65156160
    assert model.fc.in_features == 512*7*7 and model.fc.out_features == 512
    assert all(m.eps == 2e-5 for m in model.modules() if isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d)))
    assert model.features.weight.requires_grad is False
    with pytest.raises(ValueError,match="112"):
        model(torch.zeros(1,3,96,96))


def test_parameter_count_includes_frozen_weights_but_not_buffers():
    model=nn.Sequential(nn.Linear(2,3),nn.BatchNorm1d(3))
    model[0].weight.requires_grad_(False)
    counts=parameter_counts(model)
    assert counts["parameter_count"] == 15
    assert counts["trainable_parameter_count"] == 9
    assert counts["buffer_elements"] == 7
    assert effective_bits(30,15) == 16
    with pytest.raises(ValueError):
        effective_bits(1,0)


def test_artifact_detects_modified_serialized_weights(tmp_path):
    save_file({"weight":torch.ones(2,3)},str(tmp_path/"model.safetensors"))
    (tmp_path/"source-symbol.json").write_text("{}")
    manifest={"architecture":LegacyR100.architecture_id,"files":{name:{"sha256":sha256(tmp_path/name)} for name in ["model.safetensors","source-symbol.json"]}}
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    verify_artifact(tmp_path)
    with (tmp_path/"model.safetensors").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError,match="hash mismatch"):
        verify_artifact(tmp_path)


def test_loading_requires_independent_real_image_validation(tmp_path):
    save_file({"weight":torch.ones(2,3)},str(tmp_path/"model.safetensors"))
    (tmp_path/"source-symbol.json").write_text("{}")
    manifest={"architecture":LegacyR100.architecture_id,"files":{name:{"sha256":sha256(tmp_path/name)} for name in ["model.safetensors","source-symbol.json"]}}
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="validation is missing"):
        load_checkpoint(tmp_path)
    validation={"passed":True,"weights_sha256":manifest["files"]["model.safetensors"]["sha256"],"real_image_count":1}
    (tmp_path/"validation.json").write_text(json.dumps(validation))
    with pytest.raises(ValueError,match="16 real"):
        load_checkpoint(tmp_path)

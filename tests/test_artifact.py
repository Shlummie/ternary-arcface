from pathlib import Path
import json
import numpy as np
import pytest
import torch
from torch import nn
from ternary_arcface.packing.artifact import eligible_weight_names,write_artifact,read_artifact
from ternary_arcface.quant.methods import quantize_weight


class Toy(nn.Module):
    architecture_id="test_model"
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,4,3,bias=False)
        self.bn=nn.BatchNorm2d(4)
        self.prelu=nn.PReLU(4)
        self.layer1=nn.Sequential(nn.Conv2d(4,4,3,bias=False))
        self.fc=nn.Linear(4*4*4,8)


def settings(**changes):
    return {"scale":"grouped","group_size":32,"method":"optimized","packing":"base3",**changes}


def test_model_layer_selection_preserves_normalization_prelu_biases_edges_stages():
    model=Toy()
    assert set(eligible_weight_names(model))=={"conv1.weight","layer1.0.weight","fc.weight"}
    assert eligible_weight_names(model,keep_first=True,keep_last=True,keep_stages=[1])==[]
    assert eligible_weight_names(model,exclude=[r"^layer1\."] )==["conv1.weight","fc.weight"]


@pytest.mark.parametrize("packing",["base3","2bit"])
def test_packed_checkpoint_roundtrip_matches_quantizer_and_preserves_source(tmp_path,packing):
    model=Toy().eval()
    original={k:v.clone() for k,v in model.state_dict().items()}
    manifest=write_artifact(model,tmp_path,settings(packing=packing,keep_first_fp16=True,keep_last_fp16=True),{"baseline":"test"})
    state,loaded=read_artifact(tmp_path)
    target=Toy().eval()
    target.load_state_dict(state,strict=True)
    codes,scales,layout,_=quantize_weight(original["layer1.0.weight"],group_size=32)
    torch.testing.assert_close(target.layer1[0].weight,layout.reconstruct(codes,scales),rtol=0,atol=0)
    torch.testing.assert_close(target.conv1.weight,original["conv1.weight"].half().float(),rtol=0,atol=0)
    for key,value in model.state_dict().items():
        torch.testing.assert_close(value,original[key],rtol=0,atol=0)
    assert manifest["statistics"]["ternarized_parameter_count"]==model.layer1[0].weight.numel()
    storage=manifest["storage"]
    assert sum(storage[k] for k in ["codes_bytes","scales_bytes","untouched_tensor_bytes","metadata_bytes_in_model_file"])==(tmp_path/"model.tarc").stat().st_size


def test_corrupted_packed_artifact_is_rejected(tmp_path):
    write_artifact(Toy(),tmp_path,settings(),{})
    with (tmp_path/"model.tarc").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError,match="hash mismatch"):
        read_artifact(tmp_path)


def test_sidecar_storage_or_code_statistics_cannot_misreport_payload(tmp_path):
    write_artifact(Toy(),tmp_path,settings(),{})
    path=tmp_path/"manifest.json"
    original=json.loads(path.read_text())
    changed=json.loads(path.read_text())
    changed["storage"]["codes_bytes"]+=1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match="storage accounting"):
        read_artifact(tmp_path)
    original["layers"][0]["zero_codes"]+=1
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError,match="layer/code counts"):
        read_artifact(tmp_path)


def test_activation_reconstruction_exports_real_packed_artifact(tmp_path):
    model=Toy().eval()
    inputs={key:torch.randn(value.flatten(1).shape[1],12) for key,value in model.state_dict().items() if key in eligible_weight_names(model)}
    manifest=write_artifact(model,tmp_path,settings(method="activation-aware",activation_iterations=2),{"synthetic_fixture":True},activation_inputs=inputs)
    state,_=read_artifact(tmp_path)
    for layer in manifest["layers"]:
        key=layer["tensor"]
        actual=((model.state_dict()[key].flatten(1)-state[key].flatten(1))@inputs[key]).square().mean()
        assert layer["activation_mse_final"]<=layer["activation_mse_initial"]
        assert float(actual)==pytest.approx(layer["activation_mse_final"],rel=1e-5,abs=1e-7)

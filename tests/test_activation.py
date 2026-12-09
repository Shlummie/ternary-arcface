import json
import hashlib
import cv2
import numpy as np
import pytest
import torch
from torch import nn
from ternary_arcface.quant.methods import quantize_weight
from ternary_arcface.quant.activation import activation_reconstruct
from ternary_arcface.quant.calibration import pixel_hash,validate_calibration_source,capture_layer_inputs,save_calibration,load_calibration


@pytest.mark.parametrize("mode",["grouped","per-channel","per-tensor"])
def test_activation_search_uses_true_output_error_with_fp16_scales(mode):
    generator=torch.Generator().manual_seed(812)
    weight=torch.randn(5,12,generator=generator)
    x=torch.randn(12,32,generator=generator)
    x[1]=x[0]*2.5+x[1]*0.05
    codes,scales,layout,_=quantize_weight(weight,mode=mode,group_size=4)
    before=((weight-layout.reconstruct(codes,scales))@x).square().mean()
    q,alpha,details=activation_reconstruct(weight,codes,scales,layout,x,4)
    after=((weight-layout.reconstruct(q,alpha))@x).square().mean()
    assert float(after)<float(before)
    assert alpha.dtype==torch.float16
    assert set(q.unique().tolist())<={-1,0,1}
    assert details["activation_mse_final"]==pytest.approx(float(after),rel=1e-6)
    assert all(b<=a for a,b in zip(details["activation_mse_trace"],details["activation_mse_trace"][1:]))


def test_activation_rejects_wrong_or_nonfinite_samples():
    weight=torch.ones(2,4)
    codes,scales,layout,_=quantize_weight(weight,group_size=4)
    for x in [torch.ones(3,4),torch.ones(4,1),torch.full((4,4),float("nan"))]:
        with pytest.raises(ValueError,match="Calibration X"):
            activation_reconstruct(weight,codes,scales,layout,x)


def create_source(tmp_path):
    folder=tmp_path/"separate"
    folder.mkdir()
    images=[]
    for index in range(3):
        rgb=np.random.default_rng(index).integers(0,256,(112,112,3),dtype=np.uint8)
        cv2.imwrite(str(folder/f"face{index}.png"),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        images.append(rgb)
    provenance={"dataset_name":"separate synthetic test fixtures","source_url":"local synthetic random pixels for unit testing",
        "license":"test fixture","split":"independent","alignment":"synthetic fixture only",
        "aligned_112_rgb":True,"no_benchmark_images":True,"no_benchmark_pairs":True}
    path=tmp_path/"source.json"
    path.write_text(json.dumps(provenance))
    return folder,path,images


def test_calibration_rejects_encoded_and_reencoded_benchmark_content(tmp_path):
    folder,path,images=create_source(tmp_path)
    digest=hashlib.sha256((folder/"face0.png").read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="Benchmark image detected"):
        validate_calibration_source(folder,path,[],{digest},set())
    with pytest.raises(ValueError,match="Benchmark image detected"):
        validate_calibration_source(folder,path,[],set(),{pixel_hash(images[0])})
    with pytest.raises(ValueError,match="Benchmark directories"):
        validate_calibration_source(folder,path,[tmp_path],set(),set())
    source=json.loads(path.read_text())
    source["dataset_name"]="LFW evaluation pairs"
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError,match="prohibited calibration datasets"):
        validate_calibration_source(folder,path,[],set(),set())


class CaptureToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv2d(3,2,3,stride=2,padding=1)
        self.fc=nn.Linear(2*56*56,3)
    def forward(self,x):
        return self.fc(self.conv(x).flatten(1))


def test_capture_is_bounded_and_calibration_loading_checks_provenance(tmp_path):
    folder,provenance,fixtures=create_source(tmp_path)
    images,metadata=validate_calibration_source(folder,provenance,[],set(),set())
    model=CaptureToy().eval()
    values=capture_layer_inputs(model,images,["conv.weight","fc.weight"],"cpu",16,2,18)
    assert values["conv.weight"].shape==(27,16)
    assert values["fc.weight"].shape==(2*56*56,3)
    assert not model.conv._forward_pre_hooks
    metadata.update(benchmark_content_exclusion_passed=True,benchmark_fingerprints=[{"file":"test.bin","sha256":"test"}])
    output=tmp_path/"activations"
    save_calibration(output,values,metadata,"teacher-test-hash")
    loaded,info=load_calibration(output,"teacher-test-hash")
    assert info["image_count"]==3
    torch.testing.assert_close(loaded["conv.weight"],values["conv.weight"],rtol=0,atol=0)
    # Multiple retained versions of a benchmark must all be checked, with no
    # last-entry-wins ambiguity when validating the active benchmark hash.
    manifest_path=output/"manifest.json"
    manifest=json.loads(manifest_path.read_text())
    manifest["metadata"]["benchmark_fingerprints"]=[{"file":"cfp_fp.bin","sha256":"active"},{"file":"cfp_fp.bin","sha256":"old"}]
    manifest_path.write_text(json.dumps(manifest))
    load_calibration(output,"teacher-test-hash",{"cfp_fp":"active"})
    with pytest.raises(ValueError,match="current benchmark versions"):
        load_calibration(output,"teacher-test-hash",{"cfp_fp":"unchecked"})
    with pytest.raises(ValueError,match="exact FP32 checkpoint"):
        load_calibration(output,"different-teacher")
    with (output/"activations.safetensors").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError,match="hash mismatch"):
        load_calibration(output,"teacher-test-hash")

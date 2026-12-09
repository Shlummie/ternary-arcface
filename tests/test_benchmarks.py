from pathlib import Path
import json
import numpy as np
import pytest
from ternary_arcface.data.verification import BinPairs

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,pairs",[("lfw",6000),("cfp_fp",7000),("agedb_30",6000)])
def test_official_bins_have_complete_protocol_and_valid_decoded_cache(name,pairs):
    config=json.loads((ROOT/"configs/baseline.json").read_text())
    directory=ROOT/config["benchmarks"]
    if not (directory/"manifest.json").exists():
        pytest.skip("Benchmarks not downloaded")
    manifest=json.loads((directory/"manifest.json").read_text())
    info=manifest["files"][f"{name}.bin"]
    dataset=BinPairs(directory/f"{name}.bin",name,info["sha256"],info.get("decoded_rgb"))
    assert len(dataset)==2*pairs
    assert len(dataset.labels)==pairs
    pixels=dataset.batch(0,3)
    assert pixels.shape==(3,112,112,3) and pixels.dtype==np.uint8
    assert pixels.min()>=0 and pixels.max()<=255
    assert dataset.labels.sum()==pairs//2


@pytest.mark.parametrize("name",["calfw","cplfw"])
def test_fresh_official_bins_have_locked_binary_targets_and_original_cache(name):
    directory=ROOT/"data/benchmarks_casia_fresh"
    if not (directory/"manifest.json").exists(): pytest.skip("Fresh benchmarks not downloaded")
    manifest=json.loads((directory/"manifest.json").read_text())
    info=manifest["files"][f"{name}.bin"]
    dataset=BinPairs(directory/f"{name}.bin",name,info["sha256"],info["decoded_rgb"])
    assert len(dataset)==12000 and len(dataset.labels)==6000 and dataset.labels.sum()==3000
    pixels=dataset.batch(0,2)
    assert pixels.shape==(2,112,112,3) and pixels.dtype==np.uint8
    assert info["decoded_rgb"]["decoder"]=="mxnet.image.imdecode"

from pathlib import Path
import json
import torch
from safetensors.torch import load_file
from .legacy import LegacyR100
from ..utils import sha256


def verify_artifact(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("architecture") != LegacyR100.architecture_id:
        raise ValueError("Checkpoint is not the selected legacy R100 architecture")
    for name in ["model.safetensors", "source-symbol.json"]:
        actual = sha256(path / name)
        if actual != manifest["files"][name]["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for {name}")
    return manifest


def load_checkpoint(path, device="cpu", require_validation=True):
    path = Path(path)
    manifest = verify_artifact(path)
    if require_validation:
        validation_file = path / "validation.json"
        if not validation_file.exists():
            raise ValueError("Numerical conversion validation is missing; run compare_embeddings.py first")
        validation = json.loads(validation_file.read_text(encoding="utf-8"))
        if not validation.get("passed") or validation.get("weights_sha256") != manifest["files"]["model.safetensors"]["sha256"]:
            raise ValueError("Numerical conversion validation failed or refers to different weights")
        if validation.get("real_image_count", 0) < 16:
            raise ValueError("Numerical conversion validation needs at least 16 real aligned images")
    model = LegacyR100()
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise ValueError("Checkpoint has non-finite parameters")
    return model.eval().to(device), manifest

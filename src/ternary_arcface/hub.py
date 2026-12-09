"""Download the packed release and produce embeddings from aligned RGB faces."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .model.legacy import LegacyR100
from .packing.artifact import load_ternary_model


DEFAULT_REPO_ID = "shlummi/arcface-r100-ternary"


def aligned_rgb_tensor(image):
    """Convert an already aligned 112x112 RGB uint8 array/PIL image to CHW."""
    if not isinstance(image, np.ndarray):
        from PIL import Image
        if not isinstance(image, Image.Image):
            raise TypeError("Expected an RGB uint8 NumPy array or a PIL image")
        image = np.asarray(image.convert("RGB"))
    if image.shape != (112, 112, 3) or image.dtype != np.uint8:
        raise ValueError("Expected an already aligned 112x112x3 RGB uint8 face")
    return torch.from_numpy(np.ascontiguousarray(image).copy()).permute(2, 0, 1)


def load_aligned_face(path):
    """Read an aligned crop. Face detection/alignment is the caller's job."""
    from PIL import Image
    with Image.open(path) as image:
        return aligned_rgb_tensor(image)


class TernaryArcFace(nn.Module):
    """R100 with the original unpacked backend or optional packed CUDA backend.

    forward() returns raw 512-dimensional features. embed() uses raw original
    plus horizontal-flip features, sums in float64, and then L2-normalizes,
    matching the published verification protocol.
    """

    def __init__(self, backbone, manifest):
        super().__init__()
        self.backbone = backbone
        self.manifest = manifest

    @classmethod
    def from_pretrained(cls, repo_id_or_path=DEFAULT_REPO_ID, *, revision=None,
                        device="cpu", cache_dir=None, local_files_only=False,
                        token=None, backend="unpacked", packed_precision="split", cuda_graph=True):
        """Load a local release directory or one consistent Hub snapshot.

        backend='packed-cuda' keeps base-3 codes/FP16 scales and dense exclusions
        compressed in GPU memory. It needs CUDA/NVRTC and local CUDA headers.
        packed_precision='split' approximates FP32 activations with two FP16
        pieces and FP32 accumulation; 'half' rounds activations to one FP16 piece.
        backend='packed-cuda-fast' uses mixed FP16 activations, one-layer temporary
        FP16 decoding, cuDNN/cuBLAS, and one cached CUDA graph shape. The original
        packed_precision setting applies to packed-cuda. Set cuda_graph=False
        for eager fast execution with frequently changing batch sizes.
        """
        location = Path(repo_id_or_path)
        if not location.is_dir():
            from huggingface_hub import snapshot_download
            location = Path(snapshot_download(
                repo_id=str(repo_id_or_path), repo_type="model",
                revision=revision, cache_dir=cache_dir,
                local_files_only=local_files_only, token=token,
                allow_patterns=["config.json", "manifest.json", "model.tarc"],
            ))
        config = json.loads((location / "config.json").read_text(encoding="utf-8"))
        manifest = json.loads((location / "manifest.json").read_text(encoding="utf-8"))
        if config.get("architecture") != LegacyR100.architecture_id:
            raise ValueError("Release config does not describe the supported R100")
        if config.get("packed_format") != "TARC0001":
            raise ValueError("Unsupported release checkpoint format")
        if config.get("model_sha256") != manifest.get("file_sha256"):
            raise ValueError("Release config and packed manifest hashes disagree")
        if backend == "unpacked":
            backbone, verified_manifest, _ = load_ternary_model(location, device=device)
        elif backend in ["packed-cuda", "packed-cuda-fast"]:
            from .runtime.model import load_packed_model
            backbone, verified_manifest, _ = load_packed_model(location, device=device, precision=packed_precision,
                                                              strategy="fast" if backend == "packed-cuda-fast" else "tiled",
                                                              cuda_graph=cuda_graph)
        else:
            raise ValueError("Use inference backend unpacked, packed-cuda, or packed-cuda-fast")
        backbone.requires_grad_(False)
        return cls(backbone, verified_manifest).eval()

    def forward(self, pixels):
        """Return raw features for NCHW aligned RGB pixels in the 0..255 range."""
        return self.backbone(pixels)

    @torch.inference_mode()
    def embed(self, pixels, *, flip=True):
        """Return N x 512 float64 unit embeddings, with optional flip testing."""
        if not isinstance(pixels, torch.Tensor):
            raise TypeError("pixels must be a PyTorch tensor")
        if pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, 112, 112) or pixels.shape[0] == 0:
            raise ValueError("Expected a nonempty N x 3 x 112 x 112 batch")
        if pixels.dtype != torch.uint8 and not pixels.is_floating_point():
            raise TypeError("Use raw uint8 or floating-point RGB pixels")
        if not torch.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 255:
            raise ValueError("RGB pixels must be finite and in the 0..255 range")
        if self.training or self.backbone.training:
            raise ValueError("Embedding inference requires model.eval()")
        device = next(self.backbone.parameters()).device
        pixels = pixels.to(device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, enabled=False):
            features = self(pixels).to(torch.float64)
            if flip:
                features = features + self(pixels.flip(-1)).to(torch.float64)
        norms = torch.linalg.vector_norm(features, dim=1, keepdim=True)
        if not torch.isfinite(features).all() or (norms == 0).any():
            raise ValueError("Model produced a non-finite or zero embedding")
        return features / norms

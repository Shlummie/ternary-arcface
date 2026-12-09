from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import uuid
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def new_run(kind, root=None):
    root = Path(root) if root else ROOT / "results"
    now = datetime.now(timezone.utc)
    path = root / f"{kind}_{now.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def configure(seed=20260930):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")


def environment(seed=20260930):
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        revision = None
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "pytorch": torch.__version__, "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_vram_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        "bf16_supported": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        "seed": seed, "git_commit": revision, "tf32": False,
        "dependencies": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "implementation": implementation_snapshot(),
    }


def implementation_snapshot():
    sources=sorted([*(ROOT/"src").rglob("*.py"),*(ROOT/"scripts").glob("*.py")])
    try:
        revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip())
    except (subprocess.SubprocessError,FileNotFoundError):
        revision,dirty=None,None
    return {"git_commit":revision,"working_tree_has_changes":dirty,
        "source_file_sha256":{str(path.relative_to(ROOT)).replace("\\","/"):sha256(path) for path in sources}}


def parameter_counts(model):
    return {"parameter_count": sum(p.numel() for p in model.parameters()),
            "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "buffer_elements": sum(b.numel() for b in model.buffers()),
            "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters())}


def effective_bits(file_size_bytes, parameter_count):
    if file_size_bytes < 0 or parameter_count <= 0:
        raise ValueError("File size must be nonnegative and parameter count positive")
    return 8 * file_size_bytes / parameter_count

"""Snapshot first-party sources at a fixed revision; never fetch executable code at run time."""
from pathlib import Path
import hashlib
import json
import requests

ROOT = Path(__file__).resolve().parents[1]
REVISION = "1480e705287bc5d59f923b46c260ec6e3e4150f6"
FILES = {
    "model_zoo/README.md": "docs/upstream/model_zoo.md",
    "recognition/_datasets_/README.md": "docs/upstream/datasets.md",
    "recognition/arcface_torch/backbones/iresnet.py": "src/ternary_arcface/model/iresnet.py",
    "recognition/arcface_torch/eval/verification.py": "docs/upstream/verification.py.txt",
    "recognition/arcface_mxnet/symbol/fresnet.py": "docs/upstream/fresnet.py.txt",
    "recognition/arcface_mxnet/symbol/symbol_utils.py": "docs/upstream/symbol_utils.py.txt",
    "README.md": "docs/upstream/insightface_readme.md",
}

if __name__ == "__main__":
    records = []
    for source, target in FILES.items():
        url = f"https://raw.githubusercontent.com/deepinsight/insightface/{REVISION}/{source}"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path = ROOT / target
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        records.append({"upstream_path": source, "local_path": target, "url": url,
                        "sha256": hashlib.sha256(response.content).hexdigest()})
        print(source, len(response.content), flush=True)
    path = ROOT / "configs/upstream_sources.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"revision": REVISION, "files": records}, indent=2) + "\n", encoding="utf-8")

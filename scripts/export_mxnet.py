"""Run in .venv-mxnet: safely export original NDArray weights, retaining names."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import mxnet as mx


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=root / "checkpoints/original/model-r100-ii")
    args = parser.parse_args()
    original = args.original
    arrays = mx.nd.load(str(original / "model-0000.params"))
    output = original / "mxnet_arrays.npz"
    np.savez(output, **{key: value.asnumpy() for key, value in arrays.items()})
    record = {"mxnet_version": mx.__version__, "numpy_version": np.__version__,
              "original_params_sha256": digest(original / "model-0000.params"),
              "symbol_sha256": digest(original / "model-symbol.json"),
              "npz_sha256": digest(output), "array_count": len(arrays),
              "metadata_overrides": ["MXNet 1.7 Windows wheel pins obsolete numpy<1.17 and requests<2.19; isolated reference uses numpy1.23.5/requests2.32.5. Numerical validation is mandatory."]}
    (original / "export.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))

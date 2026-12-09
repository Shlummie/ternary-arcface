"""Produce embeddings from already aligned face crops; no detection/alignment."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ternary_arcface.hub import TernaryArcFace, DEFAULT_REPO_ID, load_aligned_face


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_REPO_ID, help="Hub ID or local release folder")
    parser.add_argument("--revision", help="Pin a Hub commit for reproducible downloads")
    parser.add_argument("--images", nargs="+", required=True, help="Aligned 112x112 RGB face files")
    parser.add_argument("--output", type=Path, default=Path("embeddings.npy"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--backend", default="unpacked", choices=["unpacked", "packed-cuda", "packed-cuda-fast"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-flip", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 32:
        parser.error("--batch-size must be between 1 and 32")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = TernaryArcFace.from_pretrained(args.model, revision=args.revision, device=args.device,
                                         backend=args.backend)
    chunks = []
    for start in range(0, len(args.images), args.batch_size):
        pixels = torch.stack([load_aligned_face(p) for p in args.images[start:start + args.batch_size]])
        chunks.append(model.embed(pixels, flip=not args.no_flip).cpu().numpy())
    embeddings = np.concatenate(chunks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, embeddings)
    result = {"output": str(args.output), "shape": list(embeddings.shape),
              "dtype": str(embeddings.dtype), "flip_test": not args.no_flip}
    if len(embeddings) == 2:
        result["cosine_similarity"] = float(embeddings[0] @ embeddings[1])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

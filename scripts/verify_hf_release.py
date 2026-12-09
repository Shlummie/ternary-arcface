"""Check an independent wheel install against the unchanged research reader."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile

from _bootstrap import ROOT
from prepare_hf_release import MODEL_SHA256, WHEEL, verify_inventory
from ternary_arcface.packing.artifact import load_ternary_model
from ternary_arcface.utils import configure, save_json, sha256
from hf_release_privacy import scan_release

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--evidence", type=Path, default=ROOT / "results/evidence/hf_release_validation.json")
    parser.add_argument("--packed-cuda", action="store_true", help="Also verify the installed packed CUDA backend")
    parser.add_argument("--fast-cuda", action="store_true", help="Also verify the installed fast packed CUDA backend")
    args = parser.parse_args()
    release = args.release.resolve()
    record = verify_inventory(release)
    if (args.packed_cuda or args.fast_cuda) and not torch.cuda.is_available():
        raise ValueError("Packed installation verification requires CUDA")
    privacy_scan = scan_release(release)
    with zipfile.ZipFile(release / "research-source.zip") as archive:
        if set(archive.namelist()) != set(record["research_source_members"]):
            raise ValueError("Research archive inventory disagrees")
        import hashlib
        for name, digest in record["research_source_members"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("Research source member hash mismatch")
    work = ROOT / ".tmp" / ("hf-smoke-" + uuid.uuid4().hex[:8])
    target = work / "installed"
    work.mkdir(parents=True)
    subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check",
                    "install", "--no-deps", "--no-compile", "--no-cache-dir", "--no-index",
                    "--target", str(target), str(release / WHEEL)], check=True)
    # Local images are diagnostic inputs only and never enter the release.
    images = np.load(ROOT / "data/validation_ms1mv2/rgb_inputs.npy", mmap_mode="r")[:4].copy()
    np.save(work / "faces.npy", images)
    from PIL import Image
    for i, image in enumerate(images[:2]):
        Image.fromarray(image).save(work / f"face_{i}.png")
    configure()
    pixels = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float()
    model, _, _ = load_ternary_model(ROOT / "checkpoints/distill_codes_g64_20261001")
    expected = {}
    with torch.inference_mode():
        raw = model(pixels)
        expected["raw"] = raw.numpy()
        summed = raw.double() + model(pixels.flip(-1)).double()
        expected["flip"] = (summed / summed.norm(dim=1, keepdim=True)).numpy()
        expected["single"] = (raw.double() / raw.double().norm(dim=1, keepdim=True)).numpy()
        example = model(pixels[:2]).double() + model(pixels[:2].flip(-1)).double()
        expected["example"] = (example / example.norm(dim=1, keepdim=True)).numpy()
    np.savez(work / "expected.npz", **expected)
    isolated = work / "isolated.py"
    isolated.write_text(
        "import json, runpy, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import numpy as np\n"
        "import torch\n"
        "import ternary_arcface.hub as hub\n"
        "torch.set_num_threads(8)\n"
        "torch.backends.cuda.matmul.allow_tf32=False\n"
        "torch.backends.cudnn.allow_tf32=False\n"
        "torch.backends.cudnn.benchmark=False\n"
        "torch.backends.cudnn.deterministic=True\n"
        "release, work=Path(sys.argv[2]), Path(sys.argv[3])\n"
        "assert Path(hub.__file__).is_relative_to(Path(sys.argv[1]))\n"
        "model=hub.TernaryArcFace.from_pretrained(release, device='cpu')\n"
        "pixels=torch.from_numpy(np.load(work/'faces.npy')).permute(0,3,1,2).contiguous()\n"
        "reference=np.load(work/'expected.npz')\n"
        "with torch.inference_mode():\n"
        "    outputs={'raw':model(pixels).numpy(), 'flip':model.embed(pixels).numpy(), "
        "'single':model.embed(pixels,flip=False).numpy()}\n"
        "errors={k:float(np.max(np.abs(v-reference[k]))) for k,v in outputs.items()}\n"
        "for name,value in outputs.items(): np.testing.assert_array_equal(value,reference[name])\n"
        "sys.argv=['example.py','--model',str(release),'--images',str(work/'face_0.png'),"
        "str(work/'face_1.png'),'--output',str(work/'example.npy')]\n"
        "runpy.run_path(str(release/'example.py'),run_name='__main__')\n"
        "np.testing.assert_array_equal(np.load(work/'example.npy'),reference['example'])\n"
        "(work/'result.json').write_text(json.dumps({'installed_module':str(Path(hub.__file__)),"
        "'max_absolute_errors':errors,'example_bitwise_equal':True,'shape':list(outputs['flip'].shape)}))\n",
        encoding="utf-8")
    subprocess.run([sys.executable, "-I", str(isolated), str(target), str(release), str(work)],
                   cwd=work, check=True)
    result = json.loads((work / "result.json").read_text())
    requested_backends = []
    if args.packed_cuda:
        requested_backends.append(("packed-cuda", "packed_cuda", .99999999))
    if args.fast_cuda:
        requested_backends.append(("packed-cuda-fast", "fast_cuda", .99999))
    for backend, key, minimum_cosine in requested_backends:
        packed_script = work / f"{key}_isolated.py"
        packed_script.write_text(
            "import json,sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0,sys.argv[1])\n"
            "import numpy as np, torch\n"
            "import ternary_arcface.hub as hub\n"
            "from ternary_arcface.runtime.model import resident_storage\n"
            "from ternary_arcface.utils import configure\n"
            "configure()\n"
            "release,work=Path(sys.argv[2]),Path(sys.argv[3])\n"
            "backend,key,minimum_cosine=sys.argv[4],sys.argv[5],float(sys.argv[6])\n"
            "assert Path(hub.__file__).is_relative_to(Path(sys.argv[1]))\n"
            "model=hub.TernaryArcFace.from_pretrained(release,device='cuda',backend=backend)\n"
            "pixels=torch.from_numpy(np.load(work/'faces.npy')).permute(0,3,1,2).contiguous()\n"
            "reference=np.load(work/'expected.npz')\n"
            "actual=model.embed(pixels).cpu().numpy()\n"
            "cosines=np.sum(actual*reference['flip'],axis=1)\n"
            "assert float(cosines.min()) > minimum_cosine\n"
            "tensors=[*model.parameters(),*model.buffers()]\n"
            "assert not any(t.dtype==torch.float32 and t.ndim>=2 for t in tensors)\n"
            "storage=resident_storage(model)\n"
            "assert storage['total_bytes']==38376236\n"
            "graph_memory=model.backbone.graph_memory() if backend=='packed-cuda-fast' else None\n"
            "if graph_memory is not None: assert graph_memory['cached_shapes']==1\n"
            "sys.argv=['example.py','--model',str(release),'--images',str(work/'face_0.png'),"
            "str(work/'face_1.png'),'--device','cuda','--backend',backend,'--output',str(work/f'{key}_example.npy')]\n"
            "import runpy\n"
            "runpy.run_path(str(release/'example.py'),run_name='__main__')\n"
            "example=np.load(work/f'{key}_example.npy')\n"
            "example_cosine_min=float(np.sum(example*reference['example'],axis=1).min())\n"
            "assert example_cosine_min > minimum_cosine\n"
            "(work/f'{key}_result.json').write_text(json.dumps({'installed_module':str(Path(hub.__file__)),"
            "'resident_model_storage':storage,'embedding_cosine_min':float(cosines.min()),'full_weight_shadows':False,"
            "'backend':backend,'minimum_acceptable_cosine':minimum_cosine,'graph_memory':graph_memory,"
            "'example_cosine_min':example_cosine_min,'cuda_example_verified':True,'shape':list(actual.shape)}))\n", encoding="utf-8")
        subprocess.run([sys.executable, "-I", str(packed_script), str(target), str(release), str(work),
                        backend, key, str(minimum_cosine)],
                       cwd=work, check=True)
        result[key] = json.loads((work / f"{key}_result.json").read_text())
    result.update({"status": "verified", "model_sha256": record["model_sha256"],
                   "evaluated_research_model_sha256": MODEL_SHA256, "privacy_scan": privacy_scan,
                   "release_manifest_sha256": sha256(release / "release.json"),
                   "fresh_wheel_install": True, "reused_runtime_dependencies": True,
                   "public_inputs_included": False,
                   "release_file_count": len(record["files"]) + 1})
    save_json(args.evidence, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

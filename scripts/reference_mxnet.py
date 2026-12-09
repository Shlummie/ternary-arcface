"""Run the ORIGINAL saved MXNet graph on CPU, not the converted PyTorch model."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MXNET_CPU_WORKER_NTHREADS", "8")
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import cv2
import numpy as np
import mxnet as mx


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    config=json.loads((root/"configs/baseline.json").read_text())
    parser.add_argument("--inputs", type=Path, default=root / config["validation_directory"] / "rgb_inputs.npy")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    original = root / "checkpoints/original/model-r100-ii"
    record = {"runtime":"original MXNet symbol on CPU", "mxnet":mx.__version__,
              "params_sha256":sha(original/"model-0000.params"), "symbol_sha256":sha(original/"model-symbol.json"),
              "input_sha256":sha(args.inputs),"decoder_checks":[]}
    inputs_metadata=json.loads((args.inputs.parent/"inputs.json").read_text())
    benchmark_directory=root/inputs_metadata.get("benchmark_directory","data/benchmarks")
    selected_inputs=np.load(args.inputs,allow_pickle=False)
    offset=0
    for name in ["lfw","cfp_fp","agedb_30"]:
        # Only data objects are permitted; this matches the main loader's policy.
        class DataOnly(pickle.Unpickler):
            def find_class(self, module, name):
                allowed={("numpy.core.multiarray","_reconstruct"):np.core.multiarray._reconstruct,
                         ("numpy","ndarray"):np.ndarray,("numpy","dtype"):np.dtype,
                         ("numpy.core.multiarray","scalar"):np.core.multiarray.scalar}
                if (module,name) in allowed:
                    return allowed[(module,name)]
                raise pickle.UnpicklingError(f"Forbidden global {module}.{name}")
        with (benchmark_directory / f"{name}.bin").open("rb") as stream:
            bins, labels = DataOnly(stream, encoding="bytes").load()
        error,selected_error = 0,0
        for sample_index,index in enumerate(np.linspace(0,len(bins)-1,16,dtype=int)):
            source = bins[index]
            if isinstance(source,np.ndarray):
                source=source.tobytes()
            mx_rgb = mx.image.imdecode(source).asnumpy()
            cv_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(source,dtype=np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            error = max(error, int(np.abs(mx_rgb.astype(int)-cv_rgb.astype(int)).max()))
            selected_error=max(selected_error,int(np.abs(mx_rgb.astype(int)-selected_inputs[offset+sample_index].astype(int)).max()))
        offset+=16
        record["decoder_checks"].append({"dataset":name,"image_count":16,"opencv_max_pixel_error":error,"selected_input_max_pixel_error":selected_error})
        if selected_error:
            raise ValueError("Chosen validation inputs differ from original MXNet decoded pixels")
    pixels = np.load(args.inputs,allow_pickle=False).transpose(0,3,1,2).astype(np.float32)
    symbol, arguments, aux = mx.model.load_checkpoint(str(original / "model"),0)
    module = mx.mod.Module(symbol=symbol,context=mx.cpu(),label_names=None)
    module.bind(for_training=False,data_shapes=[("data",(args.batch_size,3,112,112))],label_shapes=None)
    module.set_params(arguments,aux,allow_missing=False,allow_extra=False)
    outputs = []
    for start in range(0,len(pixels),args.batch_size):
        batch = pixels[start:start+args.batch_size]
        if len(batch) < args.batch_size:
            batch = np.concatenate([batch,np.repeat(batch[-1:],args.batch_size-len(batch),axis=0)])
        module.forward(mx.io.DataBatch([mx.nd.array(batch)],[]),is_train=False)
        outputs.append(module.get_outputs()[0].asnumpy()[:min(args.batch_size,len(pixels)-start)])
        print(f"MXNet reference {min(start+args.batch_size,len(pixels))}/{len(pixels)}",flush=True)
    target = args.inputs.parent / "mxnet_outputs.npy"
    np.save(target,np.concatenate(outputs),allow_pickle=False)
    record["output_sha256"] = sha(target)
    (target.parent / "mxnet_reference.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(record,indent=2))

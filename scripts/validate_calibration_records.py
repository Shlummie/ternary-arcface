"""Independently validate sampled raw frames using the original MXNet reader.

Run with .venv-mxnet, which contains the original MXNet 1.7 RecordIO decoder.
"""
from pathlib import Path
import hashlib
import json
import sys
import importlib.util
import argparse
import mxnet as mx
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
# Keep the legacy decoder environment independent of PyTorch. Import this
# standard-library-only parser directly rather than the data package exports.
spec=importlib.util.spec_from_file_location("bounded_recordio",ROOT/"src/ternary_arcface/data/recordio.py")
recordio=importlib.util.module_from_spec(spec)
spec.loader.exec_module(recordio)
unpack_image_record=recordio.unpack_image_record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"data/casia_calibration_128_64")
    args=parser.parse_args()
    source=ROOT/args.source
    manifest=json.loads((source/"manifest.json").read_text())
    rows={Path(row["file"]).stem:row for row in manifest["images"]}
    checks=[]
    for path in sorted((source/"validation_frames").glob("*.rec")):
        reader=mx.recordio.MXRecordIO(str(path),"r")
        payload=reader.read()
        header,image=mx.recordio.unpack(payload)
        if reader.read() is not None:
            raise ValueError("Expected exactly one original RecordIO record")
        reader.close()
        custom_header,custom_image=unpack_image_record(path.read_bytes())
        row=rows[path.stem]
        expected=(source/row["file"]).read_bytes()
        digest=hashlib.sha256(image).hexdigest()
        if image!=custom_image or image!=expected or digest!=row["encoded_sha256"]:
            raise ValueError("Original MXNet and bounded parser disagree on image bytes")
        if header.flag!=0 or int(header.label)!=row["label"] or header.id!=custom_header["record_id"]:
            raise ValueError("Original MXNet and bounded parser disagree on image header")
        rgb=mx.image.imdecode(image,to_rgb=1).asnumpy().astype(np.uint8)
        if rgb.shape!=(112,112,3):
            raise ValueError("Original image decoder did not produce aligned RGB faces")
        checks.append({"record_key":row["record_key"],"label":row["label"],"encoded_sha256":digest,
            "original_mxnet_and_custom_parser_byte_exact":True,"original_decoded_shape":list(rgb.shape),
            "original_mxnet_pixels_match_opencv":hashlib.sha256(rgb.tobytes()).hexdigest()==row["rgb_sha256"]})
    if len(checks)!=8:
        raise ValueError("Expected eight independently checked source records")
    record={"kind":"calibration_record_validation","run_id":f"calibration_record_validation_{source.name}",
        "status":"verified","results":[],"mxnet_version":mx.__version__,"checks":checks,
        "purpose":"Image/header parser equivalence; these calibration images are never evaluated as verification pairs."}
    target=ROOT/"results/evidence"/f"calibration_record_validation_{source.name}.json"
    target.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":record["status"],"record_count":len(checks),"all_image_bytes_exact":True,
        "all_original_decoded_pixels_match_opencv":all(row["original_mxnet_pixels_match_opencv"] for row in checks)},indent=2))


if __name__=="__main__": main()

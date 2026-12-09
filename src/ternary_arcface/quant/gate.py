from pathlib import Path
import json
import subprocess
from ..model.checkpoint import verify_artifact
from ..utils import ROOT,sha256


def require_baseline(checkpoint):
    checkpoint=Path(checkpoint)
    manifest=verify_artifact(checkpoint)
    gate=json.loads((checkpoint/"baseline_gate.json").read_text())
    if gate.get("passed") is not True or gate.get("weights_sha256")!=manifest["files"]["model.safetensors"]["sha256"]:
        raise ValueError("Ternarization requires a verified exact-checkpoint baseline")
    run=ROOT/gate["baseline_run"]
    if sha256(run/"metrics.json")!=gate["metrics_sha256"]:
        raise ValueError("Baseline result hash changed after its gate was issued")
    record=json.loads((run/"metrics.json").read_text())
    fp32={r["dataset"]:r for r in record["results"] if r["precision"]=="fp32"}
    if record.get("status")!="verified" or record.get("quantization_gate_passed") is not True or set(fp32)!={"lfw","cfp_fp","agedb_30"}:
        raise ValueError("Incomplete or diagnostically held FP32 baseline")
    if sha256(checkpoint/"validation.json")!=record["conversion_validation_sha256"]:
        raise ValueError("Conversion validation changed after baseline measurement")
    locked=json.loads((ROOT/"configs/benchmarks.json").read_text())
    if any(gate["dataset_sha256"][name.removesuffix('.bin')]!=value for name,value in locked["observed_file_sha256"].items()):
        raise ValueError("Baseline uses a different benchmark version")
    try:
        head=subprocess.check_output(["git","rev-parse","--verify","HEAD"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        # Require this exact verified result to exist in committed history,
        # rather than accepting any unrelated first commit as a baseline stage.
        history=subprocess.check_output(["git","log","--format=%H","--","results/evidence/baseline_status.json"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).splitlines()
        baseline_commit=None
        for commit in history:
            saved=json.loads(subprocess.check_output(["git","show",f"{commit}:results/evidence/baseline_status.json"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL))
            if saved==record:
                baseline_commit=commit
        if baseline_commit is None:
            raise ValueError("Commit this exact verified baseline result before ternarization")
    except (subprocess.SubprocessError,FileNotFoundError) as exc:
        raise ValueError("Commit the verified baseline stage before ternarization") from exc
    return gate,record,baseline_commit

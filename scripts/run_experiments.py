"""Run a deterministic, resumable experiment matrix, preserving every run."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import re
from _bootstrap import ROOT
from ternary_arcface.quant.gate import require_baseline
from ternary_arcface.utils import new_run,save_json


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/experiments.json")
    parser.add_argument("--labels",nargs="*",help="Optional exact labels to select")
    parser.add_argument("--resume",type=Path,help="Existing matrix run directory; skip completed labels")
    args=parser.parse_args()
    require_baseline(ROOT/"checkpoints/arcface_r100_fp32")
    config=json.loads(args.config.read_text())
    known=[entry["label"] for entry in config["experiments"]]
    if len(set(known))!=len(known) or any(not re.fullmatch(r"[a-zA-Z0-9_-]+",label) for label in known):
        raise ValueError("Experiment labels must be unique simple file-safe names")
    if args.labels and not set(args.labels)<=set(known):
        raise ValueError("Selected labels are not present in this experiment config")
    run=ROOT/args.resume if args.resume else new_run("matrix")
    ledger=json.loads((run/"ledger.json").read_text()) if (run/"ledger.json").exists() else {"config":config,"experiments":[]}
    if ledger["config"]!=config:
        raise ValueError("Resume requires the exact original matrix configuration")
    completed={row["label"] for row in ledger["experiments"] if row["status"]=="evaluated"}
    for entry in config["experiments"]:
        label=entry["label"]
        if label in completed or (args.labels and label not in args.labels):
            continue
        settings={**config["defaults"],**entry}
        output=ROOT/"checkpoints"/f"{run.name}_{label}"
        command=[sys.executable,str(ROOT/"scripts/ternarize.py"),"--output",str(output)]
        for key in ["method","scale","group_size","packing"]:
            command.extend(["--"+key.replace("_","-"),str(settings[key])])
        for key in ["keep_first_fp16","keep_last_fp16"]:
            if settings.get(key):
                command.append("--"+key.replace("_","-"))
        if settings.get("keep_stages"):
            command.extend(["--keep-stages",*[str(stage) for stage in settings["keep_stages"]]])
        if settings.get("calibration"):
            command.extend(["--calibration",str(ROOT/settings["calibration"])])
        if settings.get("activation_iterations"):
            command.extend(["--activation-iterations",str(settings["activation_iterations"])])
        if "seed" in settings:
            command.extend(["--seed",str(settings["seed"])])
        if settings["method"]=="block-aware":
            initial=[r for r in ledger["experiments"] if r["label"]==settings["initialize_from_label"] and r["status"]=="evaluated"]
            if len(initial)!=1:
                raise ValueError("Block experiment requires its completed initialization label")
            command=[sys.executable,str(ROOT/"scripts/reconstruct_blocks.py"),"--initialize-from",str(ROOT/initial[0]["artifact"]),
                "--output",str(output),"--input-dir",str(ROOT/settings["calibration_images"]),
                "--provenance",str(ROOT/settings["calibration_provenance"]),"--seed",str(settings["seed"])]
            for field,flag in [("block_steps","steps"),("block_batch_size","batch-size"),("block_learning_rate","learning-rate"),
                               ("block_audit_every","audit-every"),("block_selection_faces","selection-faces")]:
                command.extend(["--"+flag,str(settings[field])])
        record={"label":label,"settings":settings,"artifact":str(output.relative_to(ROOT)),"status":"started"}
        ledger["experiments"].append(record)
        save_json(run/"ledger.json",ledger)
        try:
            if not (output/"manifest.json").exists():
                subprocess.run(command,cwd=ROOT,check=True)
            subprocess.run([sys.executable,str(ROOT/"scripts/benchmark_ternary.py"),str(output),"--label",label],cwd=ROOT,check=True)
            record["status"]="evaluated"
        except subprocess.CalledProcessError as exc:
            record.update(status="failed",error=f"Command exited {exc.returncode}")
            save_json(run/"ledger.json",ledger)
            raise
        save_json(run/"ledger.json",ledger)
        print(f"Completed matrix label {label}",flush=True)
    subprocess.run([sys.executable,str(ROOT/"scripts/report.py")],cwd=ROOT,check=True)
    print(f"Matrix ledger: {run}",flush=True)

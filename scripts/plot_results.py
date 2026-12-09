"""Plot measured verification loss against actual serialized model bits.

Uses matplotlib only; can run from a separate plotting environment.
"""
from pathlib import Path
import json
import sys
import importlib.metadata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def main():
    summary=json.loads((ROOT/"results/summary.json").read_text())
    candidates=[r for r in summary["runs"] if r["kind"]=="ternary" and r["status"]=="evaluated"]
    baseline=json.loads((ROOT/"results/evidence/baseline_status.json").read_text())
    baseline_rows={row["dataset"]:row for row in baseline["results"] if row["precision"]=="fp32"}
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.hashsalt":"ternary-arcface-r100"})
    figure,axes=plt.subplots(1,3,figsize=(13,4.5),sharey=True,layout="constrained")
    colors={"broad":"#2863a4","component":"#d36a32","activation":"#8754ac","block":"#098477","distilled":"#b03865"}
    for axis,name,title in zip(axes,["lfw","cfp_fp","agedb_30"],["LFW","CFP-FP","AgeDB-30"]):
        groups={"broad":[],"component":[],"activation":[],"block":[],"distilled":[]}
        for run in candidates:
            row=next(r for r in run["results"] if r["dataset"]==name)
            component="only_" in run["run_id"]
            method=run.get("settings",{}).get("method")
            group="distilled" if method=="embedding-distilled" else ("block" if method=="block-aware" else ("activation" if method=="activation-aware" else ("component" if component else "broad")))
            groups[group].append((row["actual_weight_file_bits_per_parameter"],row["absolute_drop_percentage_points"]))
        for group,points in groups.items():
            if points:
                axis.scatter([p[0] for p in points],[p[1] for p in points],s=44,
                    marker={"component":"s","broad":"o","activation":"D","block":"^","distilled":"P"}[group],color=colors[group],alpha=0.85,
                    label={"component":"One component ternary","broad":"Broad weight-only candidates","activation":"Activation-aware candidates","block":"Joint block reconstruction","distilled":"Embedding-distilled candidates"}[group])
        baseline_row=baseline_rows[name]
        baseline_bits=8*baseline_row["weight_file_size_bytes"]/baseline_row["parameter_count"]
        axis.scatter([baseline_bits],[0],marker="*",s=130,color="#242424",label="Exact FP32 baseline")
        axis.axhline(0.5 if name=="lfw" else 1.0,color="#4b8755",ls="--",lw=1,label="Good accuracy-loss limit")
        axis.set(title=title,xlabel="Actual whole-model bits / parameter",xlim=(0,34),ylim=(-1,52))
        axis.grid(alpha=0.15)
    axes[0].set_ylabel("Verification loss vs local FP32 (percentage points)")
    axes[0].legend(loc="upper left",fontsize=8,frameon=False)
    figure.suptitle(f"Official MS1MV2 R100: {len(candidates)} measured packed candidates",fontsize=14)
    target=ROOT/"docs/figures"
    target.mkdir(exist_ok=True)
    figure.savefig(target/"accuracy_vs_storage.png",dpi=160)
    svg=target/"accuracy_vs_storage.svg"
    figure.savefig(svg,metadata={"Date":None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n",encoding="utf-8",newline="\n")
    plt.close(figure)
    (ROOT/"results/evidence/plot_environment.json").write_text(json.dumps({"matplotlib":matplotlib.__version__,"python":sys.version,
        "numpy":importlib.metadata.version("numpy"),
        "candidate_count":len(candidates),"source":"results/summary.json","x":"actual serialized model.tarc bytes * 8 / parameter_count",
        "y":"exact-checkpoint local FP32 accuracy minus candidate accuracy; no missing values inferred"},indent=2)+"\n")
    print(f"Saved measured plots under {target}")


if __name__=="__main__":
    main()

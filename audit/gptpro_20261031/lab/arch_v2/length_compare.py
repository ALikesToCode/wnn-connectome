"""Addendum E: 12-epoch mixed and 6-epoch teacher-only continuations vs Result D's incumbent and 6-epoch arms."""
import json
from pathlib import Path


def get(run):
    c = json.loads(Path(f"runs/{run}/evaluation/report.json").read_text())["cohorts"]
    return {"B": c["B"]["mask"]["mean"], "t0": c["B"]["mask"]["t0"], "t1": c["B"]["mask"]["t1"],
            "B_unlinked": c["B_unlinked"]["mask"]["mean"], "B_all": c["B"]["all"]["mean"],
            "holdout_p3": c["train_holdout"]["p3"]["mean"]}


arms = {"incumbent": "arch_v2_incumbent_ftA_s{}", "mixed6": "arch_v2_mixed_base_ftA_s{}",
        "mixed12": "arch_v2_mixed12_base_ftA_s{}", "teacher6": "arch_v2_teacher_base_ftA_s{}",
        "mixed12_pre": "arch_v2_mixed12_base_s{}", "teacher6_pre": "arch_v2_teacher_base_s{}", "mixed6_pre": "arch_v2_mixed_base_s{}"}
res = {a: {s: get(r.format(s)) for s in (0, 1, 2)} for a, r in arms.items()}
out = {"scores": res}
for a in arms:
    print(a, " | ".join(f"s{s} " + " ".join(f"{k}={v:.5f}" for k, v in res[a][s].items() if k in ("B", "B_unlinked", "holdout_p3")) for s in (0, 1, 2)))
for arm in ("mixed12", "teacher6", "mixed6"):
    for ref in ("incumbent", "mixed6"):
        if arm == ref:
            continue
        d = {s: {k: res[arm][s][k] - res[ref][s][k] for k in res[arm][s]} for s in (0, 1, 2)}
        m = {k: sum(d[s][k] for s in d) / 3 for k in d[0]}
        out[f"{arm}_minus_{ref}"] = {"per_seed": d, "mean": m}
        print(f"{arm} - {ref}: per-seed B", [round(d[s]["B"], 5) for s in d], "mean",
              {k: round(v, 5) for k, v in m.items()})
d = out["mixed12_minus_incumbent"]
gate = d["mean"]["B"] >= 0.0015 and all(d["per_seed"][s]["B"] > 0 for s in (0, 1, 2)) and d["mean"]["holdout_p3"] >= 0
out["mixed12_gate_pass"] = gate
print("mixed12 gate", gate)
Path("runs/arch_v2_20261031/length_compare.json").write_text(json.dumps(out, indent=1))

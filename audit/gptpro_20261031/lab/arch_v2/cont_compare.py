"""Continuation addendum: paired post-fine-tune deltas, continuation (mixed_base_ftA) minus incumbent_ftA, per seed."""
import json
from pathlib import Path


def get(run):
    c = json.loads(Path(f"runs/{run}/evaluation/report.json").read_text())["cohorts"]
    return {"B": c["B"]["mask"]["mean"], "B_unlinked": c["B_unlinked"]["mask"]["mean"],
            "holdout_p3": c["train_holdout"]["p3"]["mean"]}


rows = {}
for s in (0, 1, 2):
    cont, inc = get(f"arch_v2_mixed_base_ftA_s{s}"), get(f"arch_v2_incumbent_ftA_s{s}")
    rows[s] = {"cont": cont, "inc": inc, "delta": {k: cont[k] - inc[k] for k in cont}}
for s, r in rows.items():
    print(s, {k: round(v, 5) for k, v in r["cont"].items()}, {k: round(v, 5) for k, v in r["inc"].items()},
          {k: round(v, 5) for k, v in r["delta"].items()})
mean = {k: sum(r["delta"][k] for r in rows.values()) / 3 for k in ("B", "B_unlinked", "holdout_p3")}
print("mean delta", {k: round(v, 5) for k, v in mean.items()},
      "gate", mean["B"] >= 0.0005 and all(r["delta"]["B"] > 0 for r in rows.values()))

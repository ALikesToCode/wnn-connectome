"""Write a pilot continuation checkpoint in the production run format (config + state_dict, meta.json args).

.venv/bin/python -I runs/cont6_build_20261031/convert.py PILOT_RUN INCUMBENT_RUN OUT_RUN
meta.json keeps the incumbent's args (ship-style tooling rebuilds the architecture from them) and records the
conversion source; the weights are the pilot run's.
"""
import json
import sys
from pathlib import Path

import torch

pilot, incumbent, out = (Path("runs") / n for n in sys.argv[1:4])
a = torch.load(pilot / "last.pt", map_location="cpu", weights_only=False)
b = torch.load(incumbent / "last.pt", map_location="cpu", weights_only=False)
assert json.loads(a["config"]) == json.loads(b["config"]) and set(a["state_dict"]) == set(b["state_dict"])
assert a["branch_config"] is None and a["metadata"]["complete"]
out.mkdir()
torch.save({"config": a["config"], "state_dict": a["state_dict"]}, out / "last.pt")
meta = json.loads((incumbent / "meta.json").read_text())
meta["converted_from"] = {"pilot_run": str(pilot), "pilot_order_sha256": a["metadata"].get("order_sha256"),
                          "args_from": str(incumbent), "note": "args describe the incumbent base; weights are the pilot continuation"}
(out / "meta.json").write_text(json.dumps(meta, indent=1))
print("wrote", out)

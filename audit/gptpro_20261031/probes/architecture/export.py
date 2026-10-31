"""Export a pilot checkpoint to a self-contained CPU directory; no Torch at inference."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from connectome.export import export_submission
from architecture.model import DeltaGRU, model_from_checkpoint


SOLUTION = '''from pathlib import Path
import importlib.util
import sys
import hashlib
_root = Path(__file__).resolve().parent
_name = "architecture_runtime_" + hashlib.sha256(str(_root).encode()).hexdigest()[:16]
if _name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_name, _root / "architecture_runtime.py")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_name] = _module
    _spec.loader.exec_module(_module)
_Base = sys.modules[_name].PredictionModel
class PredictionModel(_Base):
    def __init__(self):
        super().__init__(_root)
'''


def export_model(model, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if not isinstance(model, DeltaGRU):
        return export_submission([model], [1.], out)
    cfg = model.branch.cfg
    tensors = model.branch.state_dict()
    if any(not torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError("nonfinite branch parameter")
    # Ordinary export is applied to the explicit base only. The wrapper is never
    # passed off as a SeqModel, and its checkpoint cannot silently drop the branch.
    export_submission([model.base], [1.], out / "base")
    arrays = {k: v.detach().cpu().numpy() for k, v in tensors.items()}
    weight = np.concatenate([arrays["qkv.weight"], arrays["gates.weight"]], axis=0).T.copy()
    bias = np.concatenate([np.zeros(3*cfg.heads*cfg.width, np.float32), arrays["gates.bias"]])
    np.savez(out / "branch.npz", mean=model.base.feat_mean.detach().cpu().numpy(),
             std=model.base.feat_std.detach().cpu().numpy(), weight=weight, bias=bias,
             head=arrays["head.weight"].T.copy())
    (out / "architecture.json").write_text(json.dumps({"format": "connectome_architecture_cpu_v2",
        "mode": cfg.mode, "heads": cfg.heads, "width": cfg.width, "norm_eps": cfg.norm_eps,
        "erase_max": cfg.erase_max, "min_decay": cfg.min_decay, "training_wy_chunk": cfg.chunk}, indent=2)+"\n")
    shutil.copyfile(Path(__file__).with_name("runtime.py"), out / "architecture_runtime.py")
    (out / "solution.py").write_text(SOLUTION)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    checkpoint = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    if checkpoint.get("metadata", {}).get("complete") is not True:
        raise ValueError("only a completed pilot can be exported by the shipping CLI")
    model = model_from_checkpoint(checkpoint)
    export_model(model, a.out)
    print(json.dumps({"export": str(a.out), "raw_bytes": sum(f.stat().st_size for f in a.out.rglob("*") if f.is_file())}))


if __name__ == "__main__":
    main()

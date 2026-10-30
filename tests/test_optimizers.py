"""--optimizer muon splits parameters between Muon and AdamW and trains end to end."""
from types import SimpleNamespace

import pytest
import torch

from connectome import train
from connectome.model import ModelConfig, SeqModel
from tests import train_harness as harness


def optimizer_args(name, muon_lr=0.0):
    return SimpleNamespace(optimizer=name, lr=2e-3, muon_lr=muon_lr, wd=1e-4)


def test_muon_takes_hidden_matrices_and_adamw_the_rest():
    model = SeqModel(ModelConfig(d_in=16, hidden=8, layers=2))
    trained = list(model.parameters())
    (adamw,) = train.make_optimizers(model, trained, optimizer_args("adamw"))
    assert isinstance(adamw, torch.optim.AdamW)
    assert sum(len(g["params"]) for g in adamw.param_groups) == len(trained)

    muon, rest = train.make_optimizers(model, trained, optimizer_args("muon", muon_lr=1e-3))
    names = {id(p): n for n, p in model.named_parameters()}
    in_muon = sorted(names[id(p)] for g in muon.param_groups for p in g["params"])
    in_rest = sorted(names[id(p)] for g in rest.param_groups for p in g["params"])
    assert in_muon == ["inp.weight", "rnns.0.weight_hh_l0", "rnns.0.weight_ih_l0",
                       "rnns.1.weight_hh_l0", "rnns.1.weight_ih_l0"]
    assert "head.weight" in in_rest and all(names[id(p)] in in_rest for p in trained if p.ndim == 1)
    assert len(in_muon) + len(in_rest) == len(trained)
    assert muon.param_groups[0]["lr"] == 1e-3 and rest.param_groups[0]["lr"] == 2e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_muon_training_runs_end_to_end(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    log, ckpt = harness.run(monkeypatch, root, tmp_path / "runs", "muon", "--optimizer", "muon")
    assert len(log) == 2 and all(torch.isfinite(torch.tensor(r["train_loss"])) for r in log)
    assert all(torch.isfinite(v).all() for v in ckpt["state_dict"].values())

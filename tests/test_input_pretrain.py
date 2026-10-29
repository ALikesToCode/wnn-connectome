"""Input-only access, ordering, and a tiny complete pretraining run."""
import argparse
import hashlib
import json
import os

import numpy as np
import pytest
import torch

from connectome.input_prediction_data import InputOnlySplit
from connectome.model import ModelConfig, SeqModel
from scripts import input_pretrain


def write_inputs(path, n=6, length=400):
    path.mkdir(parents=True)
    x = np.random.default_rng(5).normal(size=(n, length, 112)).astype(np.float32)
    np.save(path / "X.npy", x)
    np.save(path / "seq_ix.npy", np.arange(n))
    return x


def test_input_reader_needs_no_labels_or_teacher_and_sorts(tmp_path):
    x = write_inputs(tmp_path / "train")
    split = InputOnlySplit(tmp_path / "train")
    try:
        (observed,) = split.batch(np.array([4, 1]))
        np.testing.assert_array_equal(observed, x[[1, 4]])
        for options in ({"with_p": True}, {"with_t": True}):
            with pytest.raises(ValueError, match="cannot read"):
                split.batch(np.array([0]), **options)
        for ids in ([], [6], [-1], [True], [1.5]):
            with pytest.raises(ValueError, match="indices"):
                split.batch(np.asarray(ids))
    finally:
        os.close(split.Xa.fd)


def test_batch_order_matches_ordinary_trainer_and_drops_only_remainder():
    ids = np.arange(31)
    actual = input_pretrain.batch_order(ids, 8, np.random.default_rng(7))
    rng = np.random.default_rng(7)
    permutation = rng.permutation(ids)
    jobs = [permutation[i:i + 8] for i in range(0, len(ids) - 7, 8)]
    expected = [np.sort(jobs[i]) for i in rng.permutation(len(jobs))]
    np.testing.assert_array_equal(actual, expected)
    assert len(np.unique(np.concatenate(actual))) == 24


def test_loss_bounds_keep_complete_future_and_warmup():
    assert input_pretrain.loss_bounds(0, 20000, 1000) == (99, 1000)
    assert input_pretrain.loss_bounds(19000, 20000, 1000) == (19000, 19744)
    bounds = [input_pretrain.loss_bounds(i, 20000, 1000) for i in range(0, 20000, 1000)]
    assert sum(hi - lo for lo, hi in bounds) == 19744 - 99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="complete runner uses CUDA")
def test_complete_input_run_preserves_head_and_checkpoint_contract(tmp_path, monkeypatch):
    from connectome import train

    data, runs = tmp_path / "data", tmp_path / "runs"
    write_inputs(data / "train", n=54)
    (runs / "probes").mkdir(parents=True)
    chain_path = runs / "probes/chain_ids_m2.npy"
    np.save(chain_path, np.arange(55, dtype=np.int64))
    seq_path = data / "train/seq_ix.npy"
    plan = {"schema_version": 1, "n_train": 54, "n_chain_ids": 55,
            "train_seq_ix_sha256": hashlib.sha256(seq_path.read_bytes()).hexdigest(),
            "chain_ids_sha256": hashlib.sha256(chain_path.read_bytes()).hexdigest(),
            "fit_ids": list(range(48)), "holdout_ids": [48, 49, 50],
            "reserved_ids": [51, 52, 53], "exclude_valid_chains": True}
    plan_path = tmp_path / "cohort.json"
    plan_path.write_text(json.dumps(plan))
    monkeypatch.setattr(input_pretrain, "ROOT", data)
    monkeypatch.setattr(input_pretrain, "RUNS", runs)
    monkeypatch.setattr(train, "T", 400)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    args = argparse.Namespace(name="small", cohort_plan=str(plan_path), epochs=1, seed=2,
                              hidden=8, batch=16, chunk=100, lr=0.002, wd=0.0001,
                              warmup_frac=0.03, mem_frac=0.30)
    input_pretrain.run(args)
    initial = torch.load(runs / "small/initial.pt", map_location="cpu", weights_only=False)
    final = torch.load(runs / "small/last.pt", map_location="cpu", weights_only=False)
    restored = SeqModel(ModelConfig(**json.loads(final["config"])))
    restored.load_state_dict(final["state_dict"], strict=True)
    for key in initial["state_dict"]:
        if key.startswith("head"):
            torch.testing.assert_close(initial["state_dict"][key], final["state_dict"][key], rtol=0, atol=0)
    assert any(not torch.equal(value, final["state_dict"][key])
               for key, value in initial["state_dict"].items() if key.startswith("rnns"))
    assert final["research_cohort"] == initial["research_cohort"]
    assert final["input_pretraining"]["steps"] == 6
    screen = json.loads((runs / "small/input_screen.json").read_text())
    assert screen["sequences"] == 3 and screen["count"] == 3 * 45
    assert all(np.isfinite(screen[key]) for key in ("prediction", "zero", "fit_mean"))
    with pytest.raises(FileExistsError):
        input_pretrain.run(args)

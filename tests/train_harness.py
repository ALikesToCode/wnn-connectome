"""Tiny synthetic data root and TCN teacher for end-to-end connectome.train runs (CUDA only)."""
import json
import sys

import numpy as np
import torch

from connectome import data, metric
from connectome import train as train_mod
from connectome.online_teacher import teacher_outputs
from scripts.tcn_teacher import TCN

T_SYN = 240  # past the 99-row warm-up, so the first 80-row chunk only advances state


def write_split(root, name, n, seed):
    rng = np.random.default_rng(seed)
    d = root / name
    d.mkdir(parents=True)
    # piecewise-constant columns with sparse jumps, like the event-driven raw features
    jumps = rng.normal(size=(n, T_SYN, 112)) * (rng.random((n, T_SYN, 112)) < 0.05)
    np.save(d / "X.npy", jumps.cumsum(1).astype(np.float32))
    np.save(d / "Y.npy", (0.6 * rng.normal(size=(n, T_SYN, 2))).astype(np.float32))
    np.save(d / "M.npy", rng.random((n, T_SYN)) < 0.4)
    np.save(d / "seq_ix.npy", np.arange(n))
    np.save(d / "P3.npy", rng.random((n, T_SYN)).astype(np.float16))


def save_teacher(path, seed=0, lookahead=2, channels=8):
    torch.manual_seed(seed)
    cfg = {"channels": channels, "kernel": 3, "dilations": [1, 2, 4], "center": False, "lookahead": lookahead}
    model = TCN(cfg["channels"], cfg["kernel"], tuple(cfg["dilations"]), lookahead=lookahead)
    with torch.no_grad():
        model.feat_std.fill_(2.0)
    torch.save({"config": cfg, "state_dict": model.state_dict()}, path)
    return model


def write_teacher_file(teacher, root, split, name):
    """The cached-file path for the same teacher, written like tcn_teacher.predict (float16), in
    two-sequence forward passes like the two-sequence training batches."""
    teacher = teacher.cuda().eval()
    x = torch.from_numpy(np.load(root / split / "X.npy")).cuda()
    out = teacher_outputs(teacher, x, chunk=2)[0].cpu().numpy()
    np.save(root / split / f"{name}.npy", out.astype(np.float16))


def synthetic_root(tmp_path, n_train=8, n_valid=3):
    root = tmp_path / "data"
    write_split(root, "train", n_train, 1)
    write_split(root, "valid", n_valid, 2)
    return root


def run(monkeypatch, root, runs, name, *options):
    """Run connectome.train.main on the synthetic root; returns (log records, last.pt checkpoint)."""
    for mod in (data, train_mod):
        monkeypatch.setattr(mod, "ROOT", root)
    for mod in (train_mod, metric):
        monkeypatch.setattr(mod, "T", T_SYN)
    monkeypatch.setattr(train_mod, "RUNS", runs)
    # main() enables TF32 globally; restore it for later tests
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
    argv = ["train", "--name", name, "--hidden", "8", "--d-in", "8", "--batch", "2", "--chunk", "80",
            "--holdout", "2", "--epochs", "2", "--row-weight", "1", "--p-name", "P3", *options]
    monkeypatch.setattr(sys, "argv", argv)
    train_mod.main()
    out = runs / name
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    return log, torch.load(out / "last.pt", map_location="cpu", weights_only=True)

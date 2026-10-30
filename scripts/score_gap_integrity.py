"""Check sampled source alignment and a trained streaming export before the gap screen."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch

from connectome.data import WARMUP
from connectome.metric import weighted_pearson
from scripts.score_gap_audit import digest, save_json
from scripts.student_anatomy import load
from tools.utils import FEATURE_COLUMNS, TARGET_COLUMNS
from tools.utils import weighted_pearson as reference_pearson


def check_arrays():
    rows = []
    for name in ("train", "valid"):
        directory = Path("data") / name
        x, y, mask, ids = [np.load(directory / f"{key}.npy", mmap_mode="r")
                           for key in ("X", "Y", "M", "seq_ix")]
        pf = pq.ParquetFile(Path("datasets") / f"{name}.parquet")
        # Fixed endpoints and middle: an alignment sample, not an exhaustive data audit.
        for seq in (0, len(ids) // 2, len(ids) - 1):
            table = pf.read_row_group(seq, use_threads=False)
            actual_x = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
            actual_y = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
            np.testing.assert_array_equal(actual_x, x[seq])
            np.testing.assert_array_equal(actual_y, y[seq])
            assert np.all(table["seq_ix"].to_numpy() == ids[seq])
            np.testing.assert_array_equal(table["step_in_seq"].to_numpy(), np.arange(20000))
            np.testing.assert_array_equal(table["need_prediction"].to_numpy(), np.arange(20000) >= WARMUP)
            if name == "valid":
                np.testing.assert_array_equal(table["is_scored"].to_numpy(), mask[seq])
            rows.append({"split": name, "index": seq, "passed": True,
                         "input_sha256": hashlib.sha256(actual_x.tobytes()).hexdigest()})
    return rows


@torch.no_grad()
def check_export():
    directory = Path("submissions/gru128_ens6e6")
    spec = importlib.util.spec_from_file_location("gap_export", directory / "solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cpu = module.PredictionModel()
    model = load("gru128_ens6_e6", torch.device("cuda"))
    x, y, mask = [np.load(f"data/valid/{key}.npy", mmap_mode="r") for key in ("X", "Y", "M")]
    results, first = [], None
    for seq in (0, 1, 0):
        features = np.array(x[seq], np.float32)
        state, parts = None, []
        for start in range(0, len(features), 1000):
            prediction, state = model(torch.from_numpy(features[None, start:start + 1000]).cuda(), state)
            parts.append(prediction[0].cpu().numpy())
        expected = np.concatenate(parts)
        actual = np.zeros_like(expected)
        for t, row in enumerate(features):
            value = cpu.predict(SimpleNamespace(seq_ix=seq, step_in_seq=t,
                                               need_prediction=t >= WARMUP, state=row))
            if t < WARMUP:
                assert value is None
            else:
                assert value.shape == (2,) and value.dtype == np.float32
                actual[t] = value
        selected = mask[seq] & (np.arange(len(features)) >= WARMUP)
        error = float(np.max(np.abs(expected[WARMUP:] - actual[WARMUP:])))
        assert np.isfinite(actual).all() and error <= 2e-5
        scores = {"torch": [], "export": [], "truth": [], "negative_truth": []}
        for k in range(2):
            target = y[seq, selected, k]
            for name, p in (("torch", expected[selected, k]), ("export", actual[selected, k]),
                            ("truth", np.clip(target, -2, 2)), ("negative_truth", -np.clip(target, -2, 2))):
                s = reference_pearson(target, p)
                assert abs(s - weighted_pearson(target, p)) < 1e-12
                scores[name].append(s)
            assert abs(scores["truth"][-1] - 1) < 1e-12
            assert abs(scores["negative_truth"][-1] + 1) < 1e-12
        if first is None:
            first = actual.copy()
        elif seq == 0:
            np.testing.assert_array_equal(first, actual)
        results.append({"sequence": seq, "max_abs_error": error, "scores": scores})
    hashes = {str(directory / name): digest(directory / name)
              for name in ("solution.py", "config.json", "model.npz", "connectome_engine.py")}
    return {"sequences": results, "reset_replay_identical": True, "export_sha256": hashes}


def main():
    out = Path("runs/score_gap_20261030")
    out.mkdir(exist_ok=True)
    if (out / "integrity.json").exists():
        raise FileExistsError("preserve existing integrity evidence")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.3)
    result = {"array_alignment": check_arrays(), "streaming": check_export(), "passed": True}
    result["source_sha256"] = digest(__file__)
    save_json(out / "integrity.json", result)
    print({"passed": True, "alignment_sequences": 6, "streaming_passes": 3}, flush=True)


if __name__ == "__main__":
    main()

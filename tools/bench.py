"""Time a solution.py the way the platform feeds it: one DataPoint per row.

Usage: python tools/bench.py <solution_dir> [--seqs N] [--dataset PATH]
Run under `taskset -c <core>` to mimic the single-vCPU scorer.
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import FEATURE_COLUMNS, SEQUENCE_LENGTH, WARMUP, DataPoint, GlobalAccumulator  # noqa: E402

TEST_ROWS = 39_400_000


def load_model(solution_dir):
    solution_dir = Path(solution_dir).resolve()
    sys.path.insert(0, str(solution_dir))
    spec = importlib.util.spec_from_file_location("solution", solution_dir / "solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredictionModel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solution_dir")
    ap.add_argument("--seqs", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--dataset", default="datasets/valid.parquet")
    ap.add_argument("--save", default=None, help="save predictions (npz) for parity checks")
    args = ap.parse_args()

    t0 = time.perf_counter()
    model = load_model(args.solution_dir)
    init_s = time.perf_counter() - t0
    pf = pq.ParquetFile(args.dataset)
    acc = GlobalAccumulator()
    need = np.arange(SEQUENCE_LENGTH) >= WARMUP
    predict_s = 0.0
    saved = []
    for g in range(args.start, min(args.start + args.seqs, pf.num_row_groups)):
        table = pf.read_row_group(g, use_threads=False)
        seq = int(table["seq_ix"][0].as_py())
        feats = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        targets = np.column_stack([table[c].to_numpy() for c in ("t0", "t1")]).astype(np.float32)
        preds = np.zeros((SEQUENCE_LENGTH, 2), dtype=np.float32)
        t = time.perf_counter()
        for step in range(SEQUENCE_LENGTH):
            out = model.predict(DataPoint(seq, step, bool(need[step]), feats[step]))
            if out is not None:
                preds[step] = out
        predict_s += time.perf_counter() - t
        if "is_scored" in table.column_names:
            acc.add(targets, preds, table["is_scored"].to_numpy().astype(bool) & need)
        if args.save:
            saved.append(preds)
    n = acc.blocks_seen or args.seqs
    us_row = predict_s / (n * SEQUENCE_LENGTH) * 1e6
    print(f"init {init_s:.2f}s  sequences {n}  {us_row:.2f} us/row  "
          f"projected test {us_row * TEST_ROWS / 60e6:.1f} min (this CPU)")
    if acc.selected_rows:
        r = acc.result()
        print(f"WP {r['weighted_pearson']:.6f}  t0 {r['t0']:.6f}  t1 {r['t1']:.6f}")
    if args.save:
        np.savez(args.save, preds=np.stack(saved))


if __name__ == "__main__":
    main()

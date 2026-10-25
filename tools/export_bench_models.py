"""Create reproducible, private random-weight submissions for CPU benchmarks."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_name] = "1"

import torch

from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("submissions/cpu-engine-bench")
    )
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--results", default="benchmark-results.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.benchmark_only:
        results = []
        for directory in sorted(args.out.iterdir()):
            if not directory.is_dir() or not (directory / "solution.py").exists():
                continue
            command = [
                "taskset",
                "-c",
                "4",
                "uv",
                "run",
                "python",
                "tools/bench.py",
                str(directory),
                "--seqs",
                "3",
            ]
            result = subprocess.run(
                command, check=True, text=True, capture_output=True, timeout=300
            )
            print(f"{directory.name}: {result.stdout.strip()}", flush=True)
            match = re.search(r"init ([\d.]+)s.*?([\d.]+) us/row", result.stdout)
            if match is None:
                raise ValueError(f"missing timing in {result.stdout!r}")
            results.append(
                {
                    "model": directory.name,
                    "init_s": float(match[1]),
                    "us_per_row": float(match[2]),
                    "command": command,
                    "output": result.stdout,
                }
            )
        output = args.out / args.results
        if output.exists():
            raise FileExistsError(output)
        output.write_text(json.dumps(results, indent=2) + "\n")
        return
    for kind in ("gru", "lstm"):
        for size, layers in ((128, 2), (192, 2), (256, 2), (256, 3)):
            torch.manual_seed(100 + size + layers)
            cfg = ModelConfig(
                rnn=kind,
                d_in=size,
                hidden=size,
                layers=layers,
                feat_diff=True,
                ema_alphas=(0.1, 0.01),
            )
            model = SeqModel(cfg).eval()
            export_submission([model], [1.0], args.out / f"{kind}-{size}-{layers}")
    models = []
    for seed in range(3):
        torch.manual_seed(1000 + seed)
        models.append(
            SeqModel(
                ModelConfig(
                    d_in=192,
                    hidden=192,
                    layers=2,
                    feat_diff=True,
                    ema_alphas=(0.1, 0.01),
                )
            ).eval()
        )
    export_submission(models, [1 / 3] * 3, args.out / "gru-192-2-ensemble3")
    print(args.out)


if __name__ == "__main__":
    main()

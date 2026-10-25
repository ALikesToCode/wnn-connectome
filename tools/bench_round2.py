"""Prepare private round-two fixtures, or benchmark them sequentially on core 4.

Run --benchmark under blade-testlock; children inherit one-core affinity and
single-thread limits. Outputs are local evidence only, never submissions online.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = ("tiny", "gru128", "lstm128", "ensemble", "gru192")
DTYPES = ("fp32", "bf16", "int8")


def prepare(directory, gate_layout):
    import torch

    from connectome.export import export_submission
    from connectome.model import ModelConfig, SeqModel

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    trained = []
    for name in ("gru128_diff", "lstm128"):
        checkpoint = torch.load(
            ROOT / "runs" / name / "best.pt", map_location="cpu", weights_only=True
        )
        model = SeqModel(ModelConfig.from_json(checkpoint["config"]))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        trained.append(model.eval())
    torch.manual_seed(128)
    tiny = SeqModel(ModelConfig(d_in=8, hidden=8, layers=2)).eval()
    torch.manual_seed(192)
    larger = SeqModel(ModelConfig(d_in=192, hidden=192, layers=2)).eval()
    models = ([tiny], [trained[0]], [trained[1]], trained, [larger])
    for case, members in zip(CASES, models):
        for dtype in DTYPES:
            out = directory / f"{case}-{dtype}"
            export_submission(
                members,
                [1 / len(members)] * len(members),
                out,
                dtype,
                gate_layout,
            )
            print(out, flush=True)


def benchmark(directory, cases, output, dtypes=DTYPES):
    if os.sched_getaffinity(0) != {4}:
        raise RuntimeError("run with blade-testlock taskset -c 4 uv run")
    with output.open("x") as stream:
        configs = [
            (case, dtype, directory / f"{case}-{dtype}")
            for case in cases
            for dtype in dtypes
        ]
        configs += [("onnx-baseline", "fp32", ROOT / "solutions/baseline")]
        for repeat in (1, 2):
            for case, dtype, path in configs:
                command = [
                    "taskset",
                    "-c",
                    "4",
                    "uv",
                    "run",
                    "python",
                    "tools/bench.py",
                    str(path),
                    "--seqs",
                    "3",
                ]
                result = subprocess.run(
                    command, cwd=ROOT, text=True, capture_output=True, check=True
                )
                match = re.search(r"init ([\d.]+)s.*?([\d.]+) us/row", result.stdout)
                if not match:
                    raise RuntimeError(result.stdout + result.stderr)
                report = {
                    "case": case,
                    "dtype": dtype,
                    "repeat": repeat,
                    "init_s": float(match[1]),
                    "us_per_row": float(match[2]),
                    "command": command,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
                line = json.dumps(report)
                stream.write(line + "\n")
                stream.flush()
                print(line, flush=True)


def round1(directory, source):
    """Use identical fp32 parameters with the preserved first-round runtime."""
    runtime = (directory / "connectome_engine.py").read_bytes()
    for case in ("tiny", "ensemble"):
        target = directory / f"{case}-fp32"
        target.mkdir()
        for name in ("solution.py", "config.json", "model.npz"):
            (target / name).write_bytes((source / f"{case}-fp32" / name).read_bytes())
        (target / "connectome_engine.py").write_bytes(runtime)
    benchmark(
        directory, ("tiny", "ensemble"), directory / "benchmarks.jsonl", ("fp32",)
    )


def accuracy(directory, reference=None):
    from tools.accuracy_check import check

    reports = {}
    reference = reference or directory
    for case in ("gru128", "lstm128", "ensemble"):
        reports[case] = check(
            reference / f"{case}-fp32",
            [directory / f"{case}-{dtype}" for dtype in DTYPES],
            ROOT / "data/valid",
            30,
        )
    with (directory / "accuracy.json").open("x") as stream:
        json.dump(reports, stream, indent=2)
        stream.write("\n")


def verify(directory):
    directory.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "-m",
            "pytest",
            "tests/test_engine.py",
            "-x",
            "-q",
            "-s",
            "-o",
            "junit_family=xunit1",
            f"--junitxml={directory}/tests.xml",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    with (directory / "tests.txt").open("x") as stream:
        stream.write(result.stdout + result.stderr)
    print(result.stdout + result.stderr, flush=True)
    result.check_returncode()
    result = subprocess.run(
        ["uv", "run", "python", "tools/probe_engine_r2.py", "--flat-index"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    with (directory / "flat-index.txt").open("x") as stream:
        stream.write(result.stdout + result.stderr)
    print(result.stdout, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="submissions/cpu-engine-bench/r2", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument(
        "--reference",
        type=Path,
        help="separate fp32 reference set for accuracy without rebenchmarking",
    )
    parser.add_argument(
        "--gate-layout", choices=("separate", "fused"), default="separate"
    )
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--results", default="benchmarks.jsonl")
    parser.add_argument(
        "--compare",
        type=Path,
        help="then time the same cases in this separate-layout export set",
    )
    parser.add_argument(
        "--round1",
        type=Path,
        help="preserved runtime directory for overhead comparison",
    )
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--accuracy", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="run engine regressions and indexing probe before timing",
    )
    args = parser.parse_args()
    if args.benchmark:
        if args.verify:
            verify(args.out)
        if args.probe:
            print("probe: single-core kernel study", flush=True)
            result = subprocess.run(
                ["uv", "run", "python", "tools/probe_engine_r2.py"],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=True,
            )
            with (args.out / "kernels.txt").open("x") as stream:
                stream.write(result.stdout + result.stderr)
            print(result.stdout, flush=True)
        benchmark(args.out, args.cases, args.out / args.results)
        if args.compare:
            benchmark(args.compare, args.cases, args.compare / args.results)
        if args.round1:
            round1(args.round1, args.compare or args.out)
        if args.accuracy:
            accuracy(args.out, args.reference or args.compare)
            if args.compare and args.reference and args.compare != args.reference:
                accuracy(args.compare, args.reference)
    else:
        prepare(args.out, args.gate_layout)


if __name__ == "__main__":
    main()

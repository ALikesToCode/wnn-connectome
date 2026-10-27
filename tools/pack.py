"""Package and smoke-test a private submission without publishing anything."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

LIMIT_BYTES = 20_000_000
REQUIRED = ("solution.py", "connectome_engine.py", "config.json", "model.npz")
SMOKE = """import importlib.util
import sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np

directory, dataset = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location("solution", directory / "solution.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert "torch" not in sys.modules, "submission imported torch"
model = module.PredictionModel()
assert "torch" not in sys.modules, "submission initialization imported torch"
x = np.load(dataset, mmap_mode="r")[0, :300]
runs = []
for seq in (11, 12):
    values = []
    for step, row in enumerate(x):
        value = model.predict(SimpleNamespace(seq_ix=seq, step_in_seq=step,
                                             need_prediction=step >= 99, state=row))
        if step < 99:
            assert value is None
        else:
            assert value.shape == (2,) and value.dtype == np.float32
            assert np.isfinite(value).all()
            values.append(value)
    runs.append(np.stack(values))
assert np.array_equal(*runs), "repeat/reset is not deterministic"
print("smoke: 300 rows, warm-up, reset, float32, finite, deterministic; no torch")
"""


def pack_submission(directory, output=None, dataset="data/valid/X.npy"):
    directory = Path(directory).resolve()
    output = Path(output).resolve() if output else directory.with_suffix(".zip")
    dataset = Path(dataset).resolve()
    if output.exists():
        raise FileExistsError(output)
    for name in REQUIRED:
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    # optional artifacts the config points at, such as a readout head
    config = json.loads((directory / "config.json").read_text())
    files = REQUIRED + tuple(config[key] for key in ("readout",) if config.get(key))
    for name in files:
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Only the runtime artifacts belong in the archive, never caches,
    # checkpoints, training code or local validation data.
    with tempfile.TemporaryDirectory(prefix=".pack-", dir=output.parent) as scratch:
        scratch = Path(scratch)
        archive = scratch / "submission.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            for name in files:
                zipped.write(directory / name, name)
        size = archive.stat().st_size
        if size >= LIMIT_BYTES:
            raise ValueError(
                f"submission is {size:,} bytes; must be below {LIMIT_BYTES:,}"
            )
        extracted = scratch / "extracted"
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(extracted)
        environment = os.environ.copy()
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        ):
            environment[name] = "1"
        # Use a cache inside the private workspace, including when the caller
        # normally uses a shared NUMBA_CACHE_DIR.
        environment["NUMBA_CACHE_DIR"] = str(scratch / "cache")
        result = subprocess.run(
            [sys.executable, "-c", SMOKE, str(extracted), str(dataset)],
            cwd=scratch,
            env=environment,
            text=True,
            capture_output=True,
            timeout=300,
            check=True,
        )
        print(result.stdout.strip())
        # Exclusive creation also protects against a concurrent pack operation.
        with output.open("xb") as stream:
            stream.write(archive.read_bytes())
    print(f"{output}: {size:,} bytes")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dataset", default="data/valid/X.npy", type=Path)
    args = parser.parse_args()
    pack_submission(args.directory, args.out, args.dataset)


if __name__ == "__main__":
    main()

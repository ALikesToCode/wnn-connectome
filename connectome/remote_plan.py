"""Run the fixed experiment plan on a remote worker, with durable stage receipts."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path


def read_plan(path: Path) -> list[tuple[str, str, list[str]]]:
    stages = []
    names = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        parts = shlex.split(line, comments=True)
        if not parts:
            continue
        if len(parts) < 2 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", parts[0]):
            raise ValueError(f"invalid stage at line {number}")
        name, kind, *args = parts
        if kind not in {"train", "gemma"} or name in names:
            raise ValueError(f"unknown kind or duplicate stage at line {number}")
        if any(a.split("=", 1)[0] in {"--name", "--resume-every"} for a in args):
            raise ValueError(f"stage name and checkpoint interval belong to the runner (line {number})")
        names.add(name)
        stages.append((name, kind, args))
    if not stages:
        raise ValueError("empty training plan")
    return stages


def sync_files(source: Path, destination: Path) -> None:
    """Copy closed checkpoint files through temporary names before publishing them."""
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if not path.is_file() or path.name.endswith(".tmp") or path.name.startswith("."):
            continue
        target = destination / path.name
        before = path.stat()
        if target.exists() and (target.stat().st_size, target.stat().st_mtime_ns) == (
                before.st_size, before.st_mtime_ns):
            continue
        tmp = target.with_name(target.name + ".tmp")
        shutil.copy2(path, tmp)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            tmp.unlink()
            continue  # a checkpoint was replaced during copying; the next sync picks it up
        os.replace(tmp, target)


def run_plan(plan: Path, root: Path, destination: Path, *, max_seconds: int = 36000,
             sync_seconds: int = 120, python: str = sys.executable) -> dict:
    stages = read_plan(plan)
    if max_seconds <= 0 or sync_seconds <= 0:
        raise ValueError("runtime and sync interval must be positive")
    deadline = time.monotonic() + max_seconds
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    for name, kind, args in stages:
        saved, local = destination / name, runs / name
        if (saved / "DONE").exists():
            continue
        local.mkdir(exist_ok=True)
        if saved.exists() and saved.resolve() != local.resolve():
            sync_files(saved, local)
        # A complete training checkpoint is insufficient: matched scoring must also finish.
        if kind == "train":
            commands = [[python, "-u", "-m", "connectome.train", "--name", name, *args,
                         "--resume-every", "20"],
                        [python, "-u", "scripts/holdout_eval.py", name, "--batch", "16"]]
            if (local / "TRAINED").exists():
                commands = commands[1:]
        else:
            commands = [[python, "-u", "scripts/gemma_backbone.py", "--name", name, *args,
                         "--resume-every", "20"]]
        for command in commands:
            is_eval = "scripts/holdout_eval.py" in command
            output = local / ("holdout.json" if is_eval else "stdout.log")
            with output.open("w" if is_eval else "a") as log:
                child = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
                try:
                    while child.poll() is None:
                        left = deadline - time.monotonic()
                        if left <= 0:
                            child.terminate()
                            try:
                                child.wait(timeout=30)
                            except subprocess.TimeoutExpired:
                                child.kill()
                                child.wait()
                            if saved.resolve() != local.resolve():
                                sync_files(local, saved)
                            return {"state": "PAUSED", "stage": name,
                                    "resume_available": (local / "resume.pt").exists()}
                        try:
                            child.wait(timeout=min(sync_seconds, left))
                        except subprocess.TimeoutExpired:
                            if saved.resolve() != local.resolve():
                                sync_files(local, saved)
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait()
            if saved.resolve() != local.resolve():
                sync_files(local, saved)
            if child.returncode:
                raise RuntimeError(f"{name}: command failed with exit {child.returncode}; see {output}")
            if kind == "train" and not is_eval:
                (local / "TRAINED").write_text("training complete; matched evaluation pending\n")
        if not (local / "last.pt").is_file():
            raise RuntimeError(f"{name}: successful command did not save last.pt")
        (local / "DONE").write_text("training and matched evaluation complete\n")
        if saved.resolve() != local.resolve():
            sync_files(local, saved)
    return {"state": "SUCCEEDED", "stages": [stage[0] for stage in stages]}


def main():
    if not (Path("/kaggle/input").is_dir() or Path("/gcs").is_dir()):
        raise RuntimeError("training plans run on Kaggle or Vertex AI workers only")
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("--destination", type=Path, required=True)
    ap.add_argument("--max-seconds", type=int, default=36000)
    ap.add_argument("--sync-seconds", type=int, default=120)
    args = ap.parse_args()
    result = run_plan(args.plan, Path.cwd(), args.destination, max_seconds=args.max_seconds,
                      sync_seconds=args.sync_seconds)
    print(json.dumps(result), flush=True)
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "plan_status.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

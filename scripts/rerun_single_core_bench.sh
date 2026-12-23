#!/usr/bin/env bash
# Single-command quiet-window rerun for the single-core NumPy vs Numba parity & benchmark.
#
# Usage:
#   ./scripts/rerun_single_core_bench.sh               # requires quiet host (1m load <= 2.0)
#   ./scripts/rerun_single_core_bench.sh --allow-busy  # run verification pass even on a busy host
#
# Environment overrides:
#   CORE=4            Performance core ID to pin (default: 4)
#   QUIET_LOAD_MAX=2.0 Maximum 1-minute load average for quiet-window classification
#   PYTHON_BIN=python3 Python interpreter with numpy, numba, and optional scipy

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CORE="${CORE:-4}"
QUIET_LOAD_MAX="${QUIET_LOAD_MAX:-2.0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REQUIRE_QUIET=1
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --allow-busy)
            REQUIRE_QUIET=0
            ;;
        *)
            EXTRA_ARGS+=("$arg")
            ;;
    esac
done

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

CMD=("$PYTHON_BIN" "tools/bench_single_core.py"
     "--core" "$CORE"
     "--repeats" "5"
     "--quiet-load-max" "$QUIET_LOAD_MAX"
     "--json-out" "benchmarks/single_core_parity_bench.json"
     "--md-out" "benchmarks/single_core_parity_bench.md")

if [[ "$REQUIRE_QUIET" -eq 1 ]]; then
    CMD+=("--require-quiet")
fi
if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

if command -v taskset >/dev/null 2>&1; then
    CMD=("taskset" "-c" "$CORE" "${CMD[@]}")
fi

if command -v blade-testlock >/dev/null 2>&1 && [[ -z "${BLADE_TESTLOCK_HELD:-}" ]]; then
    exec blade-testlock "${CMD[@]}"
else
    exec "${CMD[@]}"
fi

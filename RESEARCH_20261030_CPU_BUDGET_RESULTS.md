# Full CPU-budget pair: runtime pass, accuracy failure

The fixed equal raw-output ENS6-seed-2 + LA16 pair is feasible locally under the
expanded runtime policy but fails its predeclared accuracy gate. Do not submit
it or tune its weights on B. The full 60-minute allowance remains available for
another candidate; the earlier 40-minute limit was an operational response to
concurrent scoring timeouts.

The [protocol](RESEARCH_20261030_CPU_BUDGET.md) was committed before measurements:
runtime at `19712a9`, accuracy gate at `17d2d9d`. The exact raw-mixture evaluator
and focused tests were committed at `44cffa9` before the new paired evaluation.
The [prior-competition review](RESEARCH_20261030_PRIOR_COMPETITIONS.md) motivated
measuring complementary models against their additional CPU cost.

## One-core feasibility

All nine processes used CPU 4, CUDA hidden and numerical threads fixed to one.
Three repeat orders used separate sets of twenty complete training sequences.
The original single-model submission directories were the controls.

| Entry | Median microseconds/row | Official single runtime | Calibrated pair runtime |
|---|---:|---:|---:|
| ENS6 seed 2 | 16.07 | 25m41s | 46.94 min |
| LA16 | 16.31 | 24m32s | 44.18 min |
| Equal pair | 29.37 | Not submitted | Use larger estimate above |

The conservative estimate is **46.94 minutes**, below 55. Its 10% stress estimate
is **51.63 minutes**, below 60. Maximum fresh-process RSS is 1,291,152 KiB
(1.23 GiB), below 12 GB. The packed archive is 1,706,350 bytes, below 20 MB.
Fresh process does not imply an empty Numba compilation cache. Intel laptop
timing calibrated by prior whole-run scores is not an AMD EPYC guarantee;
there is no official paired runtime.

A subsequent standalone run isolated `NUMBA_CACHE_DIR` in a newly created,
empty directory. It generated eleven compilation-cache files and measured
3.09 seconds initialization, 29.31 microseconds/row, 15.84 seconds complete
process wall time for twenty sequences, and 1,296,848 KiB peak RSS (1.24 GiB).
This closes the pair's local empty-cache startup check without reclassifying
the original nine runs or changing their medians. Receipt: `cold_start.json`.

The exact exported pair matches two full training sequences against live FP32
references, maximum errors 1.2964e-6 and 7.1526e-7 (limit 1e-4). Sequence replay
is bitwise identical; warmup returns None, all scored outputs are finite FP32
pairs, and CPU-only execution is verified. Packing smoke passes. The mixture
averages raw predictions before the metric clips; the older preclipped
`scripts/pair_eval.py` was not used for this result.

## Accuracy on A-only analogs

The missing ENS6 seed-2 A-only analog was trained for four fixed epochs, 1,120
updates. Its metadata matches the production recipe except the run name,
train-on-valid A instead of all, final-only evaluation and GPU memory cap.
Only last.pt was evaluated. The other two singles were fixed existing runs.
All initializer metadata passed the B-training exclusion checks. Production
all-valid checkpoints were used only for export timing/parity, not for this
quality decision.

| Model | Masked B | All-row B | Unlinked B | P3 train holdout |
|---|---:|---:|---:|---:|
| Matched ENS6 seed 2 | 0.683056829 | 0.525015446 | 0.688118481 | 0.672047558 |
| LA16 | 0.682618902 | 0.523189692 | 0.687636650 | 0.669591402 |
| Stronger ENS6 seed-0 reference | 0.683760335 | 0.525394958 | 0.688821052 | 0.670973870 |
| Equal pair | 0.683488979 | 0.525524565 | 0.688523585 | 0.671726312 |

Pair target gains versus matched ENS6 are +0.000306134 and +0.000558168. Its
masked-B gain is +0.000432151, with paired chain-bootstrap 95% interval
[+0.000028972, +0.000845417]. All-row and unlinked gains are positive.
Nevertheless, both required gates below fail:

- Gain over the best of the three singles is **-0.000271356**, versus the
  required minimum +0.000200.
- Train-holdout change is **-0.000321246**, versus the allowed floor -0.000300.

The cohorts contain 937 B sequences, 826 unlinked B sequences and 400 train
holdout sequences. The interval versus the stronger reference is
[-0.001765679, +0.000733874].
The reference differs in seed and warmup schedule; it is an available stronger
single, not the matched causal control. B has substantial prior research use,
known-chain exclusions are incomplete, and P3 is a train-mask proxy. Neither
positive point estimates nor this bootstrap establish a hidden-test gain.

## Evidence and verification

- `runs/r16_cpu_budget/runtime.json` and `measurements/bench_*.json`: all nine
  command receipts, ratios, wall times, initialization times and RSS values.
- `runs/r16_cpu_budget/parity.json` and `parity.py`: exact production-pair parity.
- `runs/r16_cpu_budget/quality.json` and `.npz`: scores, source/checkpoint hashes,
  cohort IDs, per-sequence moments, bootstrap intervals and gate decisions.
- `runs/r16_cpu_budget/independent_review.json`, `postcheck_integrity.json` and
  `cold_start.json`: reconstruction verdict, current-byte hashes and the
  additional empty-cache startup measurement.
- `runs/r16_ens6_s2_validA/meta.json` and `log.jsonl`: the fixed training recipe
  and four epochs; only the final epoch contains a B evaluation.
- `scripts/r16_pair_eval.py`: reproducible evaluator, with 56 focused evaluator
  and shared cohort/provenance tests passing.
- Five focused engine tests passed: ensemble parity, complete sequences,
  FP32 fresh-process determinism and FP32 packing/CLI. No full-suite rerun was
  needed for this separate research evaluator; no production engine changed.

An independent NumPy reconstruction reproduces all 48 summary values and both
1,000-resample chain intervals within 1e-12. It confirms exactly the two quality
failures above and checks source/checkpoint/array/archive hashes and cohorts.
The original runtime/parity receipts did not hash the export/harness bytes;
current archive-to-export consistency passes, but is not historical byte-level
provenance. The post-run integrity receipt records the current bytes explicitly.
Final lint required only import formatting; the evaluated source hash still
matches commit `44cffa9`, and AST comparison proves the final evaluator is
semantically unchanged. Ruff and all 17 evaluator tests pass after that change.
The changed source files are 147 and 66 lines; neither exceeds the file-size limit.

After all processes and the independent check finished, the generated pair
export, unused ZIP and temporary compilation cache were removed. They can be
rebuilt from the existing production checkpoints. Training results, numerical
moments, logs and receipts are retained; pre-existing submissions are untouched.
`runs/r16_cpu_budget/cleanup.json` records the exact removed paths and sizes.

The initial runtime launcher failed before inference because `/usr/bin/time`
was absent. A standard-library process wrapper supplied wall time/RSS without
changing the protocol. The initial training launcher rejected the scope-only
`Nice=5` assignment before training; `nice -n 5` supplied the same priority.
Both failed launch receipts are retained. No model run was retried after a
failed score.

At October 30 00:31 UTC the account is 86/5584, best 0.66442, **0/5 today**, 23
total and zero active. Every prior public score and duration is unchanged.
No R16 submission was made. The previous LA16 probe completed at 0.66382 in
24m32s. First place remains unachieved.

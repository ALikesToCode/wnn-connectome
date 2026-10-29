# Longer-lookahead label-half replacement outcome

The fixed replacement fails stage one. Mean paired masked-B gain is **+0.0001799**,
below the **+0.0007** gate; one pair is negative. All three pairs lose on both
all-row B and the P3-weighted train holdout. The shared-chain 95% interval is
**[-0.0007520, +0.0011121]**, crossing zero. Park this exact replacement: no reverse
fold, all-valid fine-tune, export, or submission. Three daily slots remain reserved.
First place is unachieved.

The [protocol](RESEARCH_20261029_LABEL_HALF.md) was committed as `ed52c26` before
mixture generation, training, and evaluation, and remains unchanged. Six fresh runs
completed from 10:52:07 to 10:54:18 UTC on October 29. Each used 1,120 optimizer
updates. Training ran serially with two CPU compute threads and a 30% VRAM cap.
The measured training interval is about 131 seconds; it is not an inference benchmark.

## Paired results

All numbers below use final `last.pt` checkpoints and the common FP32 evaluator
with TF32 disabled. Every difference is treatment minus its matching fresh control.

| Base seed | Control masked B | LA64 masked B | Masked B gain | All-row B gain | P3 holdout gain | Unlinked B gain |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.6837603351 | 0.6837544417 | -0.0000058934 | -0.0010392540 | -0.0009848159 | -0.0000403461 |
| 1 | 0.6829854058 | 0.6833525631 | +0.0003671574 | -0.0007663512 | -0.0008180745 | +0.0003114059 |
| 2 | 0.6829932483 | 0.6831716826 | +0.0001784343 | -0.0011015250 | -0.0011270377 | +0.0001932257 |

| Fixed requirement | Measured result | Decision |
|---|---|---|
| Mean masked-B gain >= +0.0007 | +0.0001798994 | Fail |
| Every paired masked-B gain positive | Seed 0 is negative | Fail |
| Both targets' mean gains nonnegative | t0 +0.0000255761; t1 +0.0003342227 | Pass |
| Every P3 holdout loss <= 0.0005 | Losses 0.0008181 to 0.0011270 | Fail |
| Every all-row B gain nonnegative | All three negative | Fail |
| Mean unlinked masked-B gain positive | +0.0001547618 | Pass |
| Mean-pair shared-chain 95% lower bound > 0 | -0.0007519823 | Fail |

Evaluation covers 937 B sequences, 902 known B chains, 826 B sequences unlinked to A,
and the fixed 400-sequence train holdout. The bootstrap uses 1,000 draws and seed
2026102903. Every draw resamples the same chains for all three pairs and averages
their score differences. Predictions from repeated base seeds are not independent
examples, and the statistic is not the score of an ensemble.

The mean gain lies within the speculative 0 to +0.0005 range, but does not meet the
advancement rule. Reduced target variance did not produce a sufficiently strong or
consistent causal improvement. The all-row and holdout losses also oppose treating
the small masked gain as evidence of broad improvement. This rejects the fixed
label-half replacement, not every use of privileged future information.

## Provenance and limitations

Before training, all 39 pinned input/source hashes matched. Both full float32 teacher
packets passed exact elementwise comparison against equal-weight clipped ENS6/LA64
sources, shape checks and finiteness checks. Output directories were new. The
controls retain the original real-label weights, model, optimizer and schedule;
only the treatment target differs. Current initializer and output hashes are saved.

The float32 mixer passed 6 focused tests, the two-half evaluator 39, and the paired
aggregate 34. The final full suite at `2ed6e1e` passed **892 tests in 230.25 seconds**,
with the two existing NumPy-writability and LightGBM-slice warnings. Ruff passes for
all six changed source/test files; each remains below 500 lines. Their committed
hashes match the full-suite snapshot. The independent mean and bootstrap interval
agree exactly with the committed checker, which also verifies the exact fixed
holdout IDs. Output hashes, source hashes and chain assignments match the receipts.

After rejection, the two new rebuildable mixture arrays were removed following
exact-hash and in-use checks, reclaiming 1,996,800,256 bytes. Original teacher arrays,
all six checkpoints, producer metadata, and result evidence remain available.

LA64 parameters were fitted on training sequences, but its historical checkpoint
selection used validation. ENS6 membership was selected on A. B has substantial prior
research exposure; the known chains are incomplete and P3 is a mask proxy. The
interval conditions on this fixed experiment and omits wider research-selection
uncertainty. No fresh-period or public gain has been demonstrated.

Retained evidence under `runs/r11_first_place/`:

- `label_half_plan.json`, `label_half_preparation.json`: frozen commands, gates,
  source/input hashes and complete packet verification.
- `stage_one_training.jsonl`, `r11_ftA_*.log`: exact commands, timestamps, exit codes,
  and checkpoint/metadata/log hashes.
- `label_half_forward_eval.json`, `.npz`, `.log`: FP32 measurements, sequence IDs,
  chains, per-sequence six moments, lineage checks and artifact hashes.
- `label_half_independent_check.json`: independent paired statistics and bootstrap.
- `label_half_forward_gates.json`: artifact-verified scores and every fixed gate.
- `label_half_full_suite.log`, `label_half_verification.json`: final test and
  provenance evidence; `label_half_cleanup.json` records temporary-packet removal.
- `label_half_literature_receipt.json`: primary-source evidence and coverage limits.

No public prediction was tested because the local gate failed. The conditional
0.6635-0.6670 prediction interval and 0.6650 public gate are unused. The submission
plan must not promote any of these six checkpoints.

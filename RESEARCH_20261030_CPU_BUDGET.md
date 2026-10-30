# Full CPU-budget investigation, October 30

The official inference limits are one CPU core, 16 GB RAM, no GPU and 60 minutes
for the complete test set. The former 40-minute standalone policy was an
operational response to concurrent scoring timeouts, not the competition limit.
Reassess a larger entry with no other submission active. RAM is available for
useful model state; consuming unused memory by itself adds no predictive signal.

## Fixed runtime comparison

Measure a 50/50 raw-output ensemble of the existing production checkpoints:

- `gru128_ens6_ftall_s2/last.pt`, SHA256
  d924ab196f6b9d0352cced1dac90f83742fbc8ead438151eb73b72b3fcdbb19e;
  public 0.66442 in 25m41s.
- `gru128_la16e6_ftall/last.pt`, SHA256
  1ad59f0065f1e0e90f9a59d66861361011fd7eecff91d65ddb8366cf4dff99ca;
  public 0.66382 in 24m32s.

Both are causal GRU128x2 models. Export explicit weights 0.5/0.5 with the existing
FP32 separate-gate exporter. No weight fitting, model training or B evaluation is
part of this initial timing stage. Local timing uses train.parquet rows only;
any incidental score printed by the existing benchmark is excluded from decisions.

Compare the new pair with the two exact existing single-model submission
directories. Three repeats, orders ENS6/LA16/pair, pair/ENS6/LA16,
LA16/pair/ENS6. Each repeat uses twenty complete sequences, beginning at row group
0, 20 or 40 respectively. Pin CPU 4, hide CUDA, and set all numerical thread
limits to one before importing NumPy. Record cold initialization, streaming
microseconds per row, process wall time and maximum resident memory. The current
export engine differs from the previously submitted engine; preserve that fact
and benchmark the original directories as controls.

Require finite rowwise outputs, warmup/reset behavior and live FP32 parity on two
complete training sequences with maximum absolute error at most 1e-4. The pair
must average raw member predictions, with clipping applied by the metric after
the mixture. The existing `scripts/pair_eval.py` clips members first and is not
the exact evaluator for this export.

Runtime eligibility: take the larger median pair/single ratio, calibrated with
each single's actual public runtime. Require the resulting whole-run projection
to be at most 55 minutes, and its 10% stress estimate below 60 minutes. Also
require process RSS below 12 GB and the packed archive below 20 MB. This is a
local feasibility estimate, not an AMD EPYC runtime guarantee. Any public timing
probe runs alone; never queue another submission until it finishes.

At 39.4 million rows, the gross allowance is about 91.4 microseconds per row.
The sum of the two observed single runtimes is 50m13s, including duplicated
platform overhead. Measure the pair rather than assuming that sum is its runtime.

## Accuracy decision remains separate

A feasible runtime does not establish a useful ensemble. Before opening new
quality results, specify the exact A-only analogs, raw-mixture evaluation,
per-target and all-row checks, train-holdout comparison, and decision threshold.
The production checkpoints have seen all validation labels, so their validation
score cannot qualify a public submission. Prior same-teacher seed averages and
the smaller GRU96 pair remain negative results for those tested recipes.

Primary-source reviews are recorded in
[the completed-competition report](RESEARCH_20261030_PRIOR_COMPETITIONS.md).
No current participant solution, external dataset, or pretrained weight is used.
The first-place objective remains unachieved.

## Fixed quality screen, declared before new B evaluation

Only the equal-weight pair specified above is eligible. Train its missing
A-only ENS6 analog as `r16_ens6_s2_validA`, initialized from
`runs/gru128_ens6_e6_s2/last.pt`. Match the production recipe: GRU128x2,
seed 2, four epochs, batch 64, chunk 1000, learning rate 0.0003, weight decay
0.0001, warmup fraction 0.03, gradient clip 1, FP32, ENS6 teacher at alpha 0.5,
label loss weights, true valid mask with row floor 0.05, P3 row weighting,
400-sequence train holdout, and no train sequences in fine-tuning. Change
train-on-valid from all to A. Evaluate only the final epoch and use last.pt;
do not select checkpoints from B. GPU memory fraction 0.3, two numerical CPU
threads, MemoryMax16G, MemorySwapMax2G, CPUQuota400%, Nice5.

The other member is the existing exact A-only LA16 analog,
`ft_gru_la16e6_vA_la5/last.pt` (SHA256
6d8956417c3c84a14378280497d35f6bbffe5b1b9bc22b7e8e60ff3bd3d559df).
Also evaluate `ftA_ens6base_ENS6_a0.5_s0/last.pt`, the stronger historical
A-only single. This prevents a gain over an unusually weak matched seed from
qualifying an ensemble that cannot beat an available single-model reference.
Check every initializer's valid-half metadata before scoring.

Evaluate the final FP32 raw predictions on all fixed B sequences, with TF32
disabled. Form 0.5 times each member before clipping. Report each target,
official masked B, all-row B, B excluding known chains present in A, and the
fixed 400-sequence P3-weighted train holdout. Save per-sequence six-moment
arrays, cohort IDs and source/checkpoint hashes. The chain bootstrap uses
1,000 resamples and seed 42; independently reconstruct summary scores from
the saved moments. B and the holdout have prior research exposure, and chain
exclusion is incomplete: this is an exploratory screen, not a fresh test.

All conditions must pass for one exploratory public probe:

1. Masked B exceeds the best of the three evaluated singles by at least 0.0002.
2. Against the matched ENS6 seed-2 single, both target gains, all-row B gain
   and unlinked masked-B gain are nonnegative.
3. P3-weighted train-holdout loss versus that matched single is at most 0.0003.
4. The paired chain-bootstrap 95% lower bound on masked-B gain versus the
   matched single is positive.
5. The frozen runtime, archive and export-parity gates pass.

A pass permits one standalone public probe, after recording a submission plan
and verifying zero other active submissions. It is not a production-replacement
claim; the existing three-seed replacement standard still applies. A miss
retires this exact pair: no B-selected blend weights, checkpoint selection or
seed sweep. The larger inference budget remains available for a different
independently motivated model if this pair has no useful accuracy gain.

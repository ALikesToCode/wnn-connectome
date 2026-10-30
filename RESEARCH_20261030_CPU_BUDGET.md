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

Primary-source reviews of completed competitions are in progress. No current
participant solution, external dataset, or pretrained weight is used. The
first-place objective remains unachieved.

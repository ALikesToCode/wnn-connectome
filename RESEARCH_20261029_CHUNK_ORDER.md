# Chunk-order experiment, October 29

Test whether separating consecutive updates from one sequence batch improves the
ordinary LA16-trained GRU. The current trainer performs twenty chronological
1,000-row updates on one batch before moving to the next. This is an untested
ordering hypothesis, not a measured optimization defect or a first-place route.

The previous partial state-replay experiment changed state freshness on an ENS6
student. It did not isolate batch order. Simple interleaving would itself change
the age of carried recurrent states, so two full-prefix-refresh arms are needed.

## Fixed arms and controls

All three arms use the ordinary raw-plus-difference GRU128x2, projection128 with
SiLU and a linear two-target head: 227,202 parameters, no boundary normalization.
Use exactly identical ordinary initial weights and fitting-only feature buffers
within each seed. Neither checkpoint format nor inference architecture changes.

- BASE: the existing blocked order, with detached carried state between chunks.
- REFRESH: the same blocked order. Before each supervised suffix starting at s,
  recompute the entire raw prefix [0, s) from an empty state under the current
  parameters. Use no gradients and bounded 1,000-row forward chunks. Then train
  only the suffix, retaining the same backward horizon as BASE.
- INTERLEAVE: take consecutive groups of four batches from the same epoch batch
  list, process chunk zero for all four, then chunk one for all four, and so on.
  Each suffix uses the same fresh full-prefix computation as REFRESH. The final
  group has two batches; all 78 complete batches are processed exactly once.

Prefix replay uses the same model mode and numerical settings as the suffix,
including the ordinary training TF32 settings. There is no optimizer step during
replay, no cached hidden state at its start, no future input, and no backward path
through the prefix. Raw-feature difference history must survive prefix chunks.
The first 99 rows are warmup; they affect state but contribute no target loss.

Use a narrow experimental trainer and verify BASE against the existing trainer
on synthetic inputs, including exact row/target/weight multisets and optimizer
schedule. Do not alter the production training loop for this experiment.

## Shared recipe and provenance

Six epochs, batch 128, chunk 1000, FP32, AdamW betas (0.9, 0.99), lr 0.002,
weight decay 0.0001, cosine schedule with warmup fraction 0.03, gradient clip 1.
Target is LA16 alone (alpha 1); loss uses absolute clipped true-label weights
times (P3 + 0.05). No augmentation, auxiliary loss, EMA, whitening or freezing.
The per-epoch batch list uses the same two permutations as the ordinary trainer.
All arms see the same batches; only the prescribed step order differs.
Each run has exactly 9,360 optimizer updates. Use only the final epoch 6 checkpoint.

Reuse runs/r12_input_pretraining/cohort.json, SHA256
9303d3ac3c62535ced248ba07cb256e8302847d55b2e09166dbb534d2f78c7b7:
10,051 fitting sequences, 200 screening sequences / 198 chains and 200 reserved
sequences / 198 chains. The fitting set excludes known chains touching either
reference partition or supplied validation. Both reference partitions have prior
research exposure; reserved here does not mean globally untouched.

Initial ordinary parameters are freshly generated for seeds 0, 1 and 2. Feature
buffers come from runs/r12_input_pre_s0/initial.pt, whose fitting-only statistics
and fresh seed-zero weights must be verified. Each arm receives the same state.

LA16 is the existing two-epoch, seed-zero, lookahead 16 teacher selected using
supplied validation. Its 10,207 training sequences exclude the original 400 IDs
but are not chain-purged. Teacher fitting chains touch 56 screening sequences and
48 reserved sequences. Report the complete partitions and teacher-unlinked
subsets: screening 144 sequences/143 chains, reserved 152 sequences/150 chains.
P3 is the existing nuisance model fitted on validation A. These controls do not
establish private-period transfer. No external data or participant solutions.

The trainer must not evaluate reference or validation values. The separate final
evaluator opens only the phase permitted by the gates. Hash the protocol, code,
cohort, initialization, teacher checkpoint/meta and prediction arrays.

## Synthetic runtime pilot before target training

Use the RTX 5090 serially, two numerical CPU threads and a 0.30 allocator cap.
Measure the actual model, batch 128, length 20000, chunk 1000 and pool 4, with the
same seeded synthetic inputs/labels/weights and shared initialization across
arms. Run a bounded warmup, then two timed 80-update repetitions per arm.
Synchronize the device around timing; report per-arm seconds and peak allocated
and reserved GPU memory, including all resident input/target batches.

All losses and gradients must remain finite, and each repetition must make the
same 80 updates with the prescribed schedule. Use median time divided by 80 and
multiplied by 9360 to project each six-epoch fit's optimizer workload. Require
each projected fit <=45 minutes and the sum of three <=100 minutes, with peak
memory inside the 0.30 device cap. Projection excludes disk/target loading and
evaluation; it is not a complete wall-time estimate. The real execution separately
stops any fit exceeding 45 minutes or all three fits exceeding 100 minutes.

Any feasibility failure stops before real target training. Preserve the failed
receipt; do not reduce the batch, pool, prefix or model to rescue this protocol.
Full-prefix replay requires 10.5 times ordinary forward rows per batch, while
backward rows are unchanged; this arithmetic is not a wall-time prediction.

## Accuracy decisions fixed before evaluation

After feasibility and verification pass, run BASE, REFRESH and INTERLEAVE seed 0.
Evaluate final checkpoints in FP32 with TF32 disabled on the 200 screening
sequences. Aggregate global clipped weighted Pearson over rows 99..19999,
weighted by P3 times absolute clipped true labels, then average the two targets.
Also report all-row absolute-label-weighted Pearson. Save float64 per-sequence
moments, sequence IDs and known chain IDs.

INTERLEAVE must satisfy every screening condition versus EACH control:

- Mean P3 gain >=+0.0005.
- Neither target's P3 score decreases.
- All-row mean gain >=-0.0003.
- Teacher-unlinked mean P3 gain >=0.
- All predictions and required statistics finite and nondegenerate.

Report shared-chain 95 percent intervals descriptively; no screening significance
gate is added. Report REFRESH minus BASE descriptively to separate freshness from
ordering. If the fixed INTERLEAVE gate fails, neither control is promoted and no
confirmation seeds, reserved evaluation, validation fitting or submission follows.
No pool-size, horizon, learning-rate, optimizer or epoch sweep follows a failure.

Only a screening pass permits identical three-arm seeds 1 and 2. Then open the
reserved partition once for all three seeds. Require mean paired P3 gain >=+0.001
against EACH control, each seed's P3 gain positive, each target's mean gain
nonnegative, each seed's all-row gain >=-0.0003, mean teacher-unlinked P3 gain >=0,
and the shared-chain 95 percent lower bound above zero. Use 10,000 common chain
draws with seed 2026102915 across all arms, targets and model seeds. Average paired
score differences; do not ensemble predictions or count model seeds as independent
datasets. Undefined statistics fail. Reconstruct the screen decision from saved
moments and provenance before opening any reserved row data.

A confirmation pass only qualifies a separately specified production integration
and validation-transfer comparison. LA16 members are weaker than current ENS6
production; no local screening score alone qualifies an upload. A successor must
beat the production protocol, pass trained-checkpoint CPU parity and meet the
approximately 40-minute standalone scoring budget. This experiment uses no slot.

## Evidence and execution bounds

[R2D2](https://iclr.cc/virtual/2019/poster/648) identifies recurrent-state staleness
from parameter lag in distributed replay; its abstract does not establish a benefit
for this supervised forecast. [Correlated SGD noise](https://arxiv.org/html/2306.05300v2)
analyzes momentum with a quadratic loss and shows that correlations can reduce
variance; autocorrelation is not itself evidence of harm. [Random reshuffling
counterexamples](https://proceedings.neurips.cc/paper/2020/file/42299f06ee419aa5d9d07798b56779e2-Paper.pdf)
also rule out a universal benefit claim. These motivate controls, not predicted gains.

Use blade-testlock for long checks and GPU jobs. Check shared hardware before
sizing work. Bound jobs with MemoryMax16G, MemorySwapMax2G, CPUQuota400% and Nice5.
Retain protocol, logs, receipts, checkpoints and independent score reconstruction.
Do not modify existing production artifacts or spend a submission slot. Continue
solo competition research; no team discovery or contact. First place remains open.

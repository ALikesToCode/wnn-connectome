# Learned-boundary normalization experiment, October 29

Objective: test a distinct whole-model training mechanism within solo research.
Verified first place remains unachieved. This protocol is fixed before training
or evaluating the new models. No submission slot is allocated by this document.

## Mechanism and evidence

Normalize each row's learned representation across channels at the inputs to
the two ordinary GRU layers. The projection and recurrent weights adapt during
the complete fit. This differs from fixed input whitening, raw-feature scale
branches, frozen readouts and replacing the recurrent cell with minGRU.

[Layer Normalization](https://arxiv.org/pdf/1607.06450) supports per-example,
per-time-step statistics, but its GRU equations 26-28 normalize transformations
inside the gates and candidate. The operation here is a boundary-only adaptation,
not a reproduction. [RMSNorm](https://arxiv.org/pdf/1910.07467) also reports recurrent
results but changes both feedforward and recurrent transformations; its timing
results distinguish convergence from per-step overhead. Counterevidence matters:
[Normalizing the Normalizers, section 4.2](https://arxiv.org/pdf/1611.04520) reports
plain LayerNorm LSTM perplexity 119.247 versus its baseline 115.720. The literature
does not establish a gain on this task or identify the best placement.

The strongest objection is that normalization removes magnitude and common-mode
information that may help prediction, while leaving internal recurrent transforms
untouched. The matched experiment tests whether the complete model adapts usefully.
No RMSNorm, epsilon, placement, teacher or width sweep is part of this protocol.

## Fixed three arms

All arms use the ordinary raw-plus-difference GRU128x2, input width 128, SiLU,
linear two-target head and no residual or branch. At both GRU inputs:

| Arm | Operation | Added parameters |
|---|---|---|
| BASE | Identity | 0 |
| AFFINE | gamma * u + beta | 512 |
| LAYER | gamma * (u - mean(u)) / sqrt(var(u) + 1e-5) + beta | 512 |

Mean and population variance cover the 128 channels of one row only. Place the
first operation after projection SiLU and the second on GRU0's output before
GRU1. Neither operation mutates the returned/carried recurrent hidden state.
Gamma starts at one and beta at zero. AFFINE initially matches BASE; LAYER does
not. All ordinary parameters and feature buffers must match bitwise across arms.

Use seed 0's saved random initialization from runs/r12_input_pre_s0/initial.pt,
including its fitting-only feature statistics. For seeds 1 and 2, initialize
ordinary parameters afresh with the matching torch seed and copy those same
feature statistics. Construct identity normalizers without perturbing the shared
parameter RNG. Save per-arm initial checkpoints and their provenance before fits.

Each arm receives six epochs of LA16-only distillation, alpha 1, fresh AdamW,
batch 128, chunk 1000, FP32, lr 0.002, weight decay 0.0001, betas (0.9,0.99),
gradient clip 1 and 0.03 warmup followed by the existing cosine schedule.
Retain the existing absolute clipped-label weights times (P3 + 0.05). Use the
same seed for data ordering, the same batches and 9,360 optimizer steps per run.
No augmentation, auxiliary loss, EMA, replay, freezing or validation fitting.
Use final epoch 6 only, never best.pt or an intermediate curve minimum.

## Cohort and teacher provenance

Reuse runs/r12_input_pretraining/cohort.json, SHA256
9303d3ac3c62535ced248ba07cb256e8302847d55b2e09166dbb534d2f78c7b7.
It specifies 10,051 fitting sequences, screening 200/198 known chains, and
confirmation 200/198 known chains. Fitting excludes every known chain touching
either reference partition or supplied validation. These reference sequences are
research-exposed, not globally untouched. P3 is the existing nuisance model
fitted on validation A, which has no known chain overlap with either reference
partition. Feature statistics use fitting data only.

LA16 is the historical two-epoch, seed-0, lookahead-16 TCN, selected using supplied
validation. Its original fitting set is the sorted tail after the first 400 IDs
of np.random.default_rng(0).permutation(10607): 10,207 sequences. It has no direct
row overlap with either reference partition, but its fitting chains touch 56
screening sequences/55 chains and 48 confirmation sequences/48 chains. Therefore
the historical teacher is not chain-purged. All arms share this fixed teacher.

Report the complete primary partitions and the teacher-unlinked subsets:
144 sequences/143 chains for screening and 152 sequences/150 chains for
confirmation. Each phase also requires nonnegative mean P3 gain against both
controls on its teacher-unlinked subset. This guard does not make repeated
research cohorts or a validation-selected teacher pristine private-period tests.

Use --no-valid-eval and --eval-every 99. The trainer may open validation headers
and teacher shapes, but must not evaluate validation values in this experiment.
Hash the teacher arrays, checkpoint/meta, cohort, protocol and relevant code.

## CPU feasibility before training

Export synthetic matched ordinary models, with identity feature statistics and
gamma/beta, using seed 2026102914. Verify full PredictionModel.predict parity
against PyTorch, finite outputs, causal prefixes and reset behavior. Maximum
absolute prediction error must be at most 2e-5, including nonidentity learned
gamma/beta in focused tests. Legacy/default exports must retain their behavior.

For each added arm, run five paired baseline/treatment timing repeats on the same
performance CPU core, 100,000 warmup rows and 200,000 timed synthetic rows per arm.
Use the complete wrapper with DataPoint and sequence reset every 20,000 rows,
identical inputs and alternating pair order. Both arms must have median paired
overhead at most 2 microseconds per row AND at most 10 percent of median baseline.
These limits screen implementation cost; they do not certify actual scorer time.
Failure stops allocation before real training; preserve the result, not a new limit.

## Accuracy gates

After a CPU pass, run BASE, AFFINE and LAYER seed 0 once. Evaluate only their final
checkpoints on the screening partition, FP32 with TF32 disabled. Aggregate global
clipped weighted Pearson using P3 times absolute clipped labels, rows 99..19999,
and average the two target scores. Separately report all-row absolute-label
weighted Pearson. Save float64 per-sequence moments, IDs and known chain IDs.

Screening requires all of the following versus EACH control:

- LAYER mean P3 gain at least +0.0005.
- Neither target's P3 score decreases.
- All-row mean score gain at least -0.0003.
- Teacher-unlinked subset mean P3 gain at least zero.
- All required predictions and statistics finite and nondegenerate.

Report shared-chain 95 percent intervals without an additional screening interval
gate. Failure parks this fixed recipe, including no affine-control promotion.
No confirmation seeds, reserved evaluation, B evaluation or submission follows.

Only a screen pass permits identical three-arm seeds 1 and 2. Then open the
reserved partition once for all three seeds. Require mean paired P3 gain at least
+0.001 versus EACH control, each seed's P3 gain positive, both targets' mean gains
nonnegative, each seed's all-row gain at least -0.0003, teacher-unlinked mean P3
gain nonnegative, and the shared-chain 95 percent lower bound above zero.
Use 10,000 common chain draws, seed 2026102914, across arms, targets and model
seeds. Average paired score differences; do not ensemble predictions or treat
seeds on the same sequences as independent datasets. Undefined statistics fail.

Only confirmation permits a separately recorded fixed validation transfer and
production-integration comparison. This LA16 recipe is weaker than the current
ENS6 production model; a local pass alone is not submission eligibility. A
successor must beat the production protocol, pass trained-checkpoint CPU parity,
and fit the approximately 40-minute standalone budget before entering the plan.

## Execution bounds

Use the RTX 5090 serially, checking free memory first, at most 0.30 of GPU memory,
two numerical CPU threads, and blade-testlock. Bound long jobs with MemoryMax16G,
MemorySwapMax2G, CPUQuota400% and Nice5. Retain logs, protocol/code hashes,
checkpoints and moments. Do not modify existing production artifacts, use
external data, contact participants, or spend a submission slot during this screen.

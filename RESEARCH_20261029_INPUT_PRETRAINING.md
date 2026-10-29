# Staged input-prediction experiment, October 29

Objective: find a new useful representation for the causal predictor. First place
remains unachieved. This experiment changes the initialization learned from the
supplied inputs; it does not change the failed event-clock or label-half decisions.
No result below is assumed before execution.

## Mechanism and fixed comparison

The input-only stage predicts future-window mean changes, including magnitude and
multiple intervening events. Unlike the rejected event auxiliary and feature KD,
it starts from random weights, has no simultaneous target loss, and is removed
before downstream target training. The ordinary two-layer GRU128 is unchanged.

For each of all 112 raw channels and horizons 16, 64 and 256, the raw target at row
t is mean(X[t+1:t+h+1]) minus X[t]. Targets use float64 accumulation, are detached,
and are divided by a fitting-only per-task RMS about zero. The denominator is at
least 0.01 times the corresponding raw-feature standard deviation. No centering,
label weights, P3 weights, classes, clipping, or augmentation enters this loss.
The model minimizes equal mean squared error across the 336 normalized tasks.
An external linear head decodes the top GRU state and never enters its state_dict.

Common target rows are 99 through 19743 inclusive, leaving complete 256-row
follow-up. Chunk-local targets can use future training inputs, but the recurrent
prediction at t sees only X through t. Both input and target stages carry state
across 1000-row chunks and reset between sequences. The input stage still runs
the recurrent forward pass through all 20,000 rows; censored outputs have no loss.
Feature normalization and target RMS/mean use the first 48 fitting IDs only.

Three fixed arms, seeds 0, 1 and 2:

| Arm | First stage | Downstream stage |
|---|---|---|
| SSL | 2 input-prediction epochs | 4 label epochs, original untouched target head |
| EXTRA | 2 label epochs | 4 label epochs, retain its trained target head |
| BASE | None | 4 label epochs from the shared random initialization |

The staged arms reset AdamW and schedule at the boundary. All arms share initial
trunk weights, fitting feature statistics, batch 128, chunk 1000, FP32, lr 0.002,
weight decay 0.0001, AdamW betas (0.9,0.99), gradient clip 1, and 0.03 warmup followed
by the trainer's cosine schedule. Each stage resets its NumPy ordering RNG to
the model seed, matching the existing trainer. Input-stage head creation must
not alter initial trunk/head values or the independent batch-order RNG.

The downstream objective is the existing clipped-label weighted MSE with
(P3+0.05) times absolute clipped-label weights. There is no target teacher and
no validation fitting. Use final checkpoints only. An auxiliary learning-curve
minimum or best.pt must not replace a final checkpoint.

SSL 2 + labels 4 and labels 2 + labels 4 match recurrent updates and forward rows, not
exact compute. The extra 128-to-336 head adds roughly 6.3 percent forward MACs
across the complete six epochs before implementation overhead. Record actual
elapsed time and optimizer-step counts; do not describe the comparison as
strictly compute-matched or adjust its budget after seeing outcomes.

## Cohort and provenance

Use the original fixed 400 training reference sequences. Remove every known chain
touching those sequences OR any supplied validation sequence from fitting:
10,051 fitting sequences, 78 full batch 128 batches and 1,560 updates per epoch.
A topology-only check found no reference chain linked to validation.

Shuffle the 396 reference chains with NumPy seed 2026102905; the first half are
screening, the rest confirmation. Each partition contains 200 sequences / 198 known
chains. No confirmation sequence or chain enters input training, target training,
feature/target statistics, or screening evaluation. These sequences have been used
in earlier research; they are excluded from the new models, not globally untouched.

The frozen JSON cohort manifest records exact IDs, hashes of train seq_ix.npy and
the complete runs/probes/chain_ids_m2.npy, and exclude_valid_chains=true.
Manifest: runs/r12_input_pretraining/cohort.json, SHA256
9303d3ac3c62535ced248ba07cb256e8302847d55b2e09166dbb534d2f78c7b7. Both
training stages must validate and record the same manifest hash. P3 is a fixed
nuisance model fitted on validation A, which is chain-disjoint from both reference
partitions. P3 is not a forecast target. No validation score is opened during this
screen; --no-valid-eval must suppress even the trainer's final validation pass.

## Stage-one decision

Train the three seed 0 arms once. Evaluate the SSL head at its final input-stage
checkpoint on screening X. Its aggregate normalized MSE must be at most 0.99 times
each of the zero-innovation persistence and fitting-mean baseline MSEs. Report
per-horizon/channel-group skill descriptively; no target subset can rescue failure.

Evaluate final target checkpoints in FP32 with TF32 disabled. Use clipped global
weighted Pearson, P3 times absolute clipped labels, rows 99..19999, and both targets.
Compute all-row weighted Pearson separately. Require all of:

- SSL minus EACH control mean-target P3 score is at least +0.001.
- Neither target's P3 score is worse than either control.
- All-row mean-target score is not worse than either control.
- Required predictions, losses and moments are finite and nondegenerate.

Report shared-chain 95 percent intervals, but no interval gate is added at stage
one. Failure parks this fixed recipe: no horizon/channel/epoch or B-based rescue.

## Conditional confirmation and transfer

Only a stage-one pass permits identical seeds 1/2 for all three arms. Open the
reserved 200 sequences once after those runs, evaluating all three seed pairs.
For SSL versus EACH control require mean paired score gain at least +0.0015,
every paired seed gain positive, both targets' mean gains nonnegative, every
pair's all-row gain nonnegative, and shared-chain 95 percent lower bound positive.
Use 10,000 common chain draws with seed 2026102906 across every arm, target and seed.
Average paired score differences, never pooled predictions or independent-seed
pseudo-replicates. Undefined statistics fail.

Only confirmation permits a fixed B transfer evaluation: three-seed mean gain
at least +0.002 versus BASE and +0.001 versus EXTRA, with nonnegative per-target and
all-row changes. Report full B and the subset unlinked to validation A. B is
research-reused, not a private-period estimate. Failure parks this recipe.

Passing all of this supports a separately specified privileged-teacher/member
integration experiment. It is not submission eligibility: the current production
model is stronger than the label-only baseline. A deployable successor must beat
the production protocol, pass export parity and the approximately 40-minute
standalone scorer budget before entering the submission plan.

## Evidence and execution constraints

[Predictive-State Decoders](https://proceedings.neurips.cc/paper/2017/file/61b4a64be663682e8cb037d9719ad8cd-Paper.pdf)
motivates learning recurrent state through future-observation prediction. Its
reported results concern filtering, imitation and reinforcement learning, and
its objective is joint regularization. This staged protocol is an adaptation,
not a replication or demonstrated competition improvement.

[TS2Vec](https://arxiv.org/html/2106.10466v4) motivates timestamp representation
learning and warns about unjustified invariance assumptions. Neither source
establishes the value of this particular target, horizon set or deployment.
The general gateway search returned mostly unrelated indexed papers; focused
primary-source retrieval supplied the relevant evidence.

Run training serially on GPU 0 with memory fraction 0.30 and two compute threads.
Use resource-limited jobs and the shared test lock for heavy commands. Validate
synthetic causality, target alignment, cohort exclusion, head removal and checkpoint
compatibility before any real-data fit. Save source/protocol hashes and timing.
No external data, pretrained downloads, code sharing, team contact or automatic
submission follows from this experiment. The existing three slots remain reserved.

# Bottleneck investigation — updated 2026-10-29

## Decision

Current objective: **verified first place**, raised on October 29. At the last recorded
account check, October 29 at 11:01 UTC, the rank was **84/5574**, best **0.66442**,
first **0.67450**, a **0.01008** gap. Two daily submissions were used and three remained
reserved; subsequent local experiments used no slots. The target
is unachieved; the prior top-three route map below is historical research context.
See [the first-place investigation](RESEARCH_20261029_FIRST.md).

Current scope is solo research. Do not research or contact complementary teams.
Chunk-order interleaving passes its seed-zero screen but fails the prescribed
three-seed confirmation. Reserved-cohort P3 gains are -0.00004376 / -0.00007755
versus ordinary and refreshed blocked training; both intervals include zero.
All six advancement conditions fail against each control, including negative
teacher-unlinked means and a seed-zero all-row loss beyond the fixed floor.
The ordinary control reproduces the prior six-epoch baseline bitwise. Park the
fixed recipe; no sweep, B evaluation, production fine-tune or submission follows.
See [the confirmation result](RESEARCH_20261029_CHUNK_ORDER_RESULTS.md).

Whole-model learned-boundary normalization has now completed. It passes CPU
feasibility but its P3 gains of +0.00038789 / +0.00044780 versus ordinary and
affine-only controls miss both fixed +0.0005 gates. Both intervals include zero;
the positive teacher-unlinked subset cannot override the complete-partition gate.
This is an insufficient positive signal, not evidence of universal harm.
No confirmation, B evaluation or submission follows. See
[the result](RESEARCH_20261029_BOUNDARY_NORM_RESULTS.md).

Learned error-feedback memory passes its fixed CPU feasibility test but fails the
real-data accuracy gate in both adapter-held-out cohorts. DELTA loses 0.01092810
and 0.00528930 to the unchanged base, with both 95 percent intervals below zero.
It beats the weaker MEMORY control, which cannot rescue the base-relative failure.
No sweep, full-training continuation, B evaluation, export or submission follows.
See [the fixed memory result](RESEARCH_20261029_FAST_MEMORY_RESULTS.md).

Staged future-input pretraining also fails its fixed screening gate. Despite 56.2%
lower input-prediction error than persistence, its final target P3 score loses
0.00112019 to four label epochs and 0.00250387 to the two-plus-four label control.
All-row gains do not override those losses. No reserved-cohort or B evaluation,
confirmation seeds, export or submission follows. See
[the result and uncertainty](RESEARCH_20261029_INPUT_PRETRAINING_RESULTS.md).

The October 29 label-half replacement also fails its fixed local gate. Across three
fresh base-matched pairs, replacing raw labels with LA64 gives +0.0001799 masked B
(required +0.0007), an interval crossing zero, and losses in every all-row B and
P3 holdout comparison. No reverse-fold run or submission follows. See
[the outcome](RESEARCH_20261029_LABEL_HALF_RESULTS.md). This does not establish a
universal causal-model ceiling or complete the first-place objective.

The event-clock review's missing student comparison also fails its predeclared
training gate: LA64 loses 0.0011416 on dense rows, while its +0.0018059 gain at
17-64 rows has an interval crossing zero. Positive pooled and class-3 contrasts
provide partial timing evidence, but cannot rescue the failed benefit condition.
No event teacher or submission follows. See
[the corrected diagnostic](RESEARCH_20261029_EVENT_DIAGNOSTIC_RESULTS.md).

Optimize for a prize-winning improvement, not preservation of a non-prize rank. Keep the current
production artifacts immutable while using bounded, falsifiable experiments to choose a redesign.
There is no measured winning replacement yet. The best recorded public recipe remains
`gru128_ens6_ftall_s2` (0.66442; earlier seeds 0.66404 / 0.66403), rank 81/5565 at 2026-10-29
06:31 UTC. Seed 0 uses a different fine-tune warmup from seeds 1/2. This small sample does not estimate
the full seed-noise distribution, and the public/private relationship is unknown.

The first executed direction is a gradient-allocation and intermediate-representation audit. Both
have now run. Neither found a material correction worth deploying. Do not turn their negative
results into a universal causal ceiling, or spend another broad loss/readout sweep on these recipes.
The controlled instrument-memory architecture, matched clock comparison, and follow-up state-hold
probe are now complete. Neither the new models nor their A-selected blends pass the advancement
criteria; the state-hold probe selects the unmodified baseline on A. Stop this specific clock/branch
experiment: no additional seed, fine-tune, export work or submission is justified. Remaining routes
include input/target representation and isolated training approximations. Cancellation was requested
for the old pending read-only architecture audit; no unreturned conclusions were used.

## Route map to a top-three score (2026-10-29)

Position: best public 0.66442, rank 81/5565 on 2026-10-29 at 06:31 UTC. Third is 0.67387 and first
0.67450, leaving gaps of 0.00945 and 0.01008. Today's train-label probe scored 0.66405 and failed its
unchanged 0.6650 advancement gate. The matched warmup, causal-scale, fixed-prefix context and
signed-area follow-ups did not establish a qualified improvement. Three daily slots remain reserved;
no measured route closes the top-three gap.
See RESEARCH_20261029_PUBLIC_FOLLOWUP.md for the public receipts, controls and fixed decisions.

| Route | Status | Evidence | Plausible public upside | Next action |
|---|---|---|---|---|
| Merge with a complementary team | Outside current scope: continue solo | Historical blend algebra: at equal quality +0.003 needs weighted prediction correlation <= 0.982, +0.010 needs <= 0.941; ours correlate 0.995-0.999. Rules forbid private sharing before a merge and make joins final | No measured candidate or qualified gain | No team discovery, contact or joining |
| New causal direction/innovation information (quiet rows, class 3) | Open; no candidate | Sol r4: direction carries 94-98% of the lookahead gap; book-state memory and event-anchored lead features within +-0.0005 | Large if found; low probability | Only with a new representation idea, screened as a residual head on frozen ENS6 first |
| Refreshed teacher ENS6R -> GRU128 | **Fixed recipe and continuation screen closed** (2026-10-29) | Teacher +0.0008 B, but students +0.00007 base / -0.00005 after the fine-tune (three paired seeds). Fitting-only paired retention is about one-third, but only one seed meets the predeclared continuation criteria | No demonstrated gain | Do not repeat the recipe or advance a continuation on this evidence; the diagnostic does not establish a universal capacity limit |
| Train-label stage (`gru128_ens6_trlab_ftall`) | **Closed by public gate** (2026-10-29) | Public 0.66405 below fixed 0.6650; matched-warmup local B +0.000283 has a chain interval crossing zero | No qualified gain | Drop stage; no replicate |
| Shorter final-stage warmup | **Matched control negative** (2026-10-29) | 0.03 versus 0.10 changes masked B -0.0000054, holdout +0.0000028 | No measured benefit | Retain original control schedule |
| Causal-scale branch during valid-A fine-tuning | **Fixed test closed** (2026-10-29) | Raw-path-preserving normalization gains +0.000043 B versus ordinary, +0.000045 versus equal-size control; fixed gates fail | No qualified gain | No horizon sweep, replication, export or submission |
| First-99-row prefix summary interacting with frozen hidden state | **Fixed fitting-data screen closed** (2026-10-29) | Two chain-disjoint evaluation cohorts lose 0.000550 / 0.001224 versus base; additive, shuffled and hidden-product gates fail | No qualified gain | No recurrent training or prefix/dimension sweep from this evidence; this is not a universal context-information limit |
| Explicit cross-instrument signed area over 64 transitions | **Fixed fitting-data screen closed** (2026-10-29) | Two new chain-disjoint evaluation cohorts lose 0.001143 / 0.000474 versus base; common, symmetric, shuffled-order and hidden-product gates fail | No qualified gain | Park the fixed basis; no training, window/projection sweep, export or submission; see RESEARCH_20261029_AREA_RESULTS.md |
| Wider, more diverse privileged-teacher portfolio | Downgraded | ENS6 was already Caruana-selected from 25 small students; the ENS6R student kept ~10% of its capacity-driven teacher gain | small | Only with new members a GRU128 can copy (new objectives or information, not width); each must add >= 0.0005 A-selected teacher B |
| One-layer GRU256 / 128, GRU224 / 96, GRU96 pair | **Closed, negative** (2026-10-29) | All fit the budget; after the matched valid-A fine-tune -0.0003 to -0.0015 B vs GRU128, pair -0.0007; one layer of 256 loses the width gain on LA16ENS | 0 | None |
| Low-rank recurrence, native int8/BF16 kernels | Closed with the above | Enablers only, and no deployable shape beats GRU128 | 0 | None |
| Robust final selection | Adopted | Wunder shake-up precedent (3rd public -> 12th private); the official FAQ warns the hidden test mask may select moments unlike the visible validation subset | Protects rank, adds no signal | Frozen evaluation card, paired seeds, no new hypotheses after 2026-11-10; every final pick must also hold up on all valid rows (see NOTES.md) |

Closed by measurement (do not reopen without a new mechanism): readouts (local +0.001 to +0.002, public
-0.00005); Pearson-loss fine-tune and gamma-2 weighting; histogram, HL-Gauss and exact joint-lattice heads;
GRU192/256 capacity after the fine-tune; minGRU, instrument memory, state hold, longer chunks; same-teacher
seeds and seed averages; out-of-fold, feature-KD, curriculum and horizon-mix teachers; period reweighting, AdaBN
and reconstructed-label adaptation; weight interpolation or extrapolation along the valid fine-tune (lam 1 is
the B optimum); mixup, density dropout, event auxiliaries, class-only fine-tunes; lookahead
and near-future mask weights; engineered, book-state-memory and event-anchored features; two full models in one
submission (61m57s timeout under scorer concurrency). Not permitted: external data, future or cross-sequence
test rows, full-test normalization, current participants' solutions.

The train-label stage and fixed causal-scale fine-tune have now failed their advancement gates.
Their results do not establish a universal ceiling, but give no basis for spending the remaining three
slots on those recipes. A new mechanism still needs controlled local evidence before another submission.
Top three is not supported by any measured route.

## What the actual baseline computes

Saved `runs/gru128_ens6_e6/meta.json`, not model defaults, specifies:

1. 112 current inputs plus 112 first differences. No EMA/event/extra features.
2. Fixed training-fitted feature normalization.
3. A 224-to-128 linear projection followed by SiLU: **28,800 parameters**.
4. Two dense 128-unit GRUs: **99,072 parameters each**.
5. A linear 128-to-2 head: **258 parameters**.

Total **227,202 parameters**. Forward state spans the entire sequence, but gradients detach at each
1,000-row chunk boundary. This is not a 1,000-row forward-context limit. The first 99 rows are warm-up;
losses later in the first chunk can still propagate through them.

References: `connectome/model.py:186`, `connectome/model.py:256`, `connectome/train.py:595`,
`connectome/train.py:669`. Weight magnitude alone cannot identify information flow or importance:
correlated inputs, basis changes, gates and downstream weights all matter.

Preserved SHA256 fingerprints:

- `runs/gru128_ens6_e6/last.pt`: `a0c7ac35e914a8c1d49daba1a18ad60fe60d97df0faa64569d1b198709c109cb`
- `runs/gru128_ens6_ftall/last.pt`: `cc4b498249ce22d187096792d1fb6c1304e22ef78ff7b694eb80839ae1af4f57`
- `submissions/gru128_ens6_ftall.zip`: `b0a4e7b70415696b31e2322a1b8f62a258cd479bcafea9b437e5074296b552f1`

## Experiment 1: follow the training gradient

Implementation: `scripts/gradient_audit.py`, with synthetic reconstruction, non-mutation, edge-case,
CUDA retained-graph, and end-to-end CLI tests in `tests/test_gradient_audit.py`.

Replay the frozen train-only ENS6 checkpoint on two independent 128-sequence batches per cohort,
using the original 1,000-row chunks beginning at 0, 9,000 and 19,000. Cohorts: model-fitting train
sequences, the 400-sequence train holdout, and valid B. Sample 256 sequences per cohort. Carry all
preceding inputs with the same fixed checkpoint, never update parameters, and omit warm-up loss.
Class labels from the recorded lattice metadata stratify the diagnostic only; they are not model
inputs. P3 and true-mask objectives use exactly the same rows and predictions.

Partition gradients retain the ORIGINAL full-batch, target-wise denominator. Independently
normalizing each class would measure a different objective. Norms do not add, and norm ratios are
not percentage allocations of learning. Historical Adam states were not saved: these are
instantaneous objective gradients, not a reconstruction of actual optimizer updates during training.

Results:

- Class contributions reconstruct the full gradient with relative error at most **8.16e-7** across
  all 18 batch/chunk checks. The synthetic FP64 test is much tighter. No reconstruction defect found.
- Class-3 contribution norm / full-gradient norm is **0.29–0.95** across the three cohorts. It is
  not absent or consistently tiny. This ratio can exceed one in general because of cancellation.
- Class-3 versus other-class gradient cosine on B: **-0.083 to 0.531**, median **0.296**. On fitting
  train batches: **-0.034 to 0.150**, median **0.022**. No consistent severe opposition appears in
  this sample. This does not rule out conflict earlier in training or in a finer stratum.
- B label-loss gradients under P3 versus the exact scored mask: cosine **0.728–0.975**, median
  **0.910**. Keeping the same 0.05 floor in both gives median **0.928**. There is a difference, but
  not evidence here that a gross mask-direction error explains the plateau.
- None of the 18 frozen production gradients reaches the norm-1 clipping threshold. No evaluated
  prediction is outside the metric's clipping interval. Neither says clipping was absent earlier.
- On B, label gradients are **36–110 times** the tiny teacher-imitation gradients. The directions
  vary substantially. A model near its teacher optimum naturally has a small imitation gradient;
  large label gradients can be noise or calibration, not necessarily transferable signal.

Decision: reject an immediate weight/clipping fix. Keep explicit gradient and mask audits available
for future changed recipes; do not rerun class-only specialists merely because class 3 is difficult.

Artifacts: `runs/probes/gradient_{B,trainfit,holdout}_v1.json`. Measured core runtimes 5.4/6.8/7.3 s;
peak GPU allocation about 3.3 GB. Runs used `blade-testlock`, two CPU compute threads and CUDA.

### Audit issues and current repair status

- Pure `--loss corr` previously omitted configured row weights. Commit `d567e2d` repaired
  that path, with a CUDA training regression in `tests/test_training_weights.py`. The final
  683-test suite passes it. The best recipe uses MSE, so this repair does not explain or
  improve its score. The earlier wording that this defect remained open was stale.
- `best.pt` uses all-valid selection unless `--train-on-valid A`; all-valid fine-tuning also
  evaluates on its own training labels (`connectome/train.py:695`). All new probes explicitly use
  `last.pt` and refuse adapted checkpoints in the layer study.
- The multi-source scheduler previously floored the combined count while batching floored each
  source separately. Commit `fc68947` introduced `optimizer_step_count`, matching complete
  per-source batches and chunks with supervised rows. This is repaired and covered by the
  final suite; the single-source baseline replay was unaffected by the original issue.

## Experiment 2: is useful information stranded before the final layer?

Implementation: `scripts/layer_probe.py` and `tests/test_layer_probe.py`.

Freeze the entire baseline. Fit residual ridge readouts using:

- **h2:** final hidden state, a head-refit control;
- **h1+h2:** bypass from the first recurrent layer;
- **u+h2:** bypass from the input projection;
- **h2+h2²:** equal-width nonlinear final-state control.

The latter three have equal feature counts; this does not equate their statistical capacity.
Ridge and shrinkage are selected using four recording-chain folds inside the fit data, including
zero correction as a genuine option. Per-fold weighted scaling uses training-fold moments only.
Sample at most 256 fitting rows per sequence with inverse inclusion weights, so sequences with
more scored rows keep their population weight. Evaluation uses every post-warm-up row of all 937
B sequences (true mask) and all 400 train-holdout sequences (P3, no floor). Recompute global
weighted moments, rather than averaging sequence correlations. Confidence intervals resample
recording chains; they remain conditional on the tested family and omit historical selection bias.

### Train-period fits: 1,024 fitting sequences

| Readout | B gain vs frozen base | Train-holdout gain |
|---|---:|---:|
| h2 | -0.000027 | +0.000014 |
| h1+h2 | -0.000098 | -0.000031 |
| u+h2 | -0.00000008 | -0.000006 |
| h2+h2² | +0.000012 | -0.000022 |

Every interval crosses zero. Some cross-validated heads select zero shrinkage. Removing train
holdout sequences linked to fit sequences (382 remain) does not improve the conclusion.

### Valid-A fits: all 936 A sequences, no B fitting

| Readout | B gain vs frozen base | B chain-bootstrap 95% interval | Train-holdout gain |
|---|---:|---|---:|
| h2 | +0.000332 | [-0.000662, +0.001203] | -0.000769 |
| h1+h2 | +0.000420 | [-0.000551, +0.001282] | -0.001029 |
| u+h2 | +0.000564 | [-0.000348, +0.001451] | -0.000888 |
| h2+h2² | +0.000525 | [-0.000653, +0.001540] | -0.000692 |

The frozen base reproduces **B 0.682362434 / train holdout 0.670761995**, matching previous results.
Excluding B sequences linked to A leaves 826 sequences; gains shrink to +0.00010–+0.00039.
No head passes the predeclared promotion gate: B >= base+0.002 and >= h2-control+0.001, train
holdout >= base-0.0005, and a positive B chain-bootstrap lower bound.

Decision: do not add a skip readout or nonlinear head to production. These particular frozen
features do not expose a material, transferable correction to these probes. This does NOT prove
that the layers contain no other recoverable information, or that end-to-end redesign cannot help.

Artifacts: `runs/probes/layer_{train,A}_v1.{json,npz}`. Core runtime 30.6/21.9 s, peak GPU
allocation 3.02/2.75 GB. The stored coefficients and per-sequence moments permit reproduction.

## Controlled architecture trial: independent instrument memory

Pre-registered before full training on 2026-10-28. This is a research candidate, not an improved
submission yet. Implementation commit: `16d19a1`.

Keep a two-layer row-clock GRU with width 112, so every new row still influences the forecast.
In parallel, each instrument gets a private projection of its own 52 current values plus 52
first differences, followed by a 48-unit GRU. These branches are fed BEFORE the shared input
projection, not after the old mixed first GRU. Their states and an elementwise cross-instrument
product join the main state at the readout. The extra eight raw columns remain available to the
main row core. No physical queue ordering, instrument swap symmetry, or label-at-inference is assumed.

Two models have identical initial parameters, targets, loss weights, optimizer, schedule and data:

- `gru112_inst48_event_la16_s0`: each private memory updates only when any of its instrument's raw
  columns changes. The first sequence row initializes it. i0 and i1 have independent event clocks.
- `gru112_inst48_row_la16_s0`: both private memories update every row. This is the capacity and
  input-routing control, separating clock effects from just adding branches/interactions.

Both have **215,890 parameters**, below the 227,202-parameter original. Worst-case dense matrix
multiply count is approximately 213,760 MACs/row versus 225,536 for the reference; nonlinear and
bookkeeping costs are NOT included, so this is not a CPU-runtime guarantee. No CPU export is permitted
until an exact implementation, numerical parity and real throughput checks exist. Distillation to
an ordinary GRU is an alternative if the architecture becomes a genuinely stronger causal teacher.

Use the existing six-epoch LA16 recipe, not ENS6 imitation: LA16 supplies training-only future context,
so a new causal representation has more opportunity than merely recopying the existing causal ensemble.
Reference `gru128_la16a1_e6` uses the same seed, sampling, labels/P3 weights and schedule. The disabled
new flag preserves initialization, forward computation and checkpoint compatibility; current matched
row/event models are trained from scratch, not initialized from the baseline.

Commands: `bash tools/run_instrument.sh event 0` and `bash tools/run_instrument.sh row 0`.
Each refuses to overwrite a prior run, trains six epochs, and computes full B plus train-holdout
scores from `last.pt`. Run in separate user-systemd units capped at 20 GB host memory and 40% VRAM,
with `blade-testlock` and two CPU compute threads each. Keep the old submission untouched.

Advancement criteria, before results:

1. Evaluate each final checkpoint, never pick the best B epoch. Report both targets and class-3
   behavior; random B remains a research set, not unseen-period proof.
2. Either a standalone model or an A-only selected convex blend with `gru128_ens6_e6` must reach
   **B >= 0.68436** (+0.002 versus the best train-only single), with P3 train holdout no worse than
   baseline -0.0005 and neither target materially degraded. Blend weights restricted to
   {0, .25, .5, .75, 1}, chosen on A only; report both families, not only the winner.
3. Only a qualifying result earns seed 1 and the staged valid-A fine-tune. An event/row difference
   attributes a clock benefit only if it repeats; a row-model win may instead support input routing.
4. A future submission additionally requires causal rowwise parity, size and conservative CPU-time
   gates. Do not use a public slot for a barely different or unexportable prototype.

Verification: **429 tests pass**, two existing warnings; seven pre-existing production-file lint
findings are unchanged and none introduced. Twenty new tests cover first-row initialization,
private input isolation, distinct clocks with identical initial weights, full/chunk/row equivalence,
future-prefix invariance, gradients, checkpoint loading, disabled behavior, CLI integration and an
export guard. Real batch128/T1000 smoke: finite gradients, peak chunk allocation about 2.57 GB for
both new models. Median training step 0.0306 s (row), 0.0769 s (event), versus 0.0197 s reference.
These short CUDA timings exclude data loading/full-sequence storage and are not scorer timings.
Artifact `runs/probes/instrument_step_v1.json`; reproducible benchmark `tools/bench_instrument.py`.

### Independent check and trigger-rate measurement

A bounded independent assessment completed successfully through OpenCode Go / Gemini 4 Argon.
No active functional bug was identified. The event-vs-row pair isolates the update rule, but either
model versus the old GRU128 bundles width reduction, private input routing and bilinear readout.
Do not attribute a baseline gain to one of those changes without a follow-up ablation.

The assessment correctly distinguishes the **matched-teacher research comparison** from the
**best-model advancement gate**. Keep the 0.68436 gate unchanged for production-oriented advancement.
Additionally, before inspecting either training run's score, declare a secondary research criterion:
a candidate gaining at least +0.002 B over `gru128_la16a1_e6`, with a positive paired chain-bootstrap
lower bound and train holdout no worse than that matched reference -0.0005, can earn ONE ENS6-target
follow-up. That is not promotion, not an assumption that teacher and architecture gains add, and not
permission to lower the deployment gate. Report per-target scores and all tested candidates.

Measured rather than assumed event frequency: `runs/probes/instrument_event_rates_v1.json`, 64 random
B sequences and 64 random train-holdout sequences (seed 20261028), all 19,901 post-warm-up rows each.
Compare each instrument's full 52-column change flag with its 22-column price flag. Classes come from
recorded lattice metadata solely for diagnostics, not inference. Results on the sampled B sequences:

| Input change rate | Instrument 0 | Instrument 1 |
|---|---:|---:|
| Any own-column change, all sampled classes | 91.55% | 54.31% |
| Price-only change, all sampled classes | 29.74% | 12.66% |
| Any own-column change, class 3 subset | 95.20% | 17.69% |
| Price-only change, class 3 subset | 32.89% | 7.19% |

The event clock is close to row-clock frequency for i0, but NOT for class-3 i1. On the train-holdout
sample, class-3 any-change rates are 94.44% / 18.52%, a similar asymmetry. Across all sampled B
classes, the longest non-updating spans are 272 rows (i0) and 1,213 rows (i1). An aggregate >60% step
rate by itself would not establish near-identical dynamics; run lengths and state sensitivity matter.
This measurement strengthens the relevance of preserving i1 information through inactivity, but is
NOT evidence of a score improvement. Do not change the trigger mid-run to price-only: that would
answer a different question and discard volume/trade information without evidence.

The dropout observation is a future configuration-contract issue, not a current-run defect:
dropout is zero here; the option presently regularizes the shared core, not private branches.
Do not block a potentially valid core-only regularization policy just to turn a review note into a
fix. If nonzero dropout is tested later, specify its scope and add coverage explicitly.
A state-freezing probe was proposed as a follow-up, with the caveat that held-state counterfactuals
are out of the trained distribution and need rate-matched disruption controls. Runtime was initially
unmeasured; its completed results and measured cost are recorded below.

## Completed trial and state-intervention results

Both six-epoch runs completed successfully. Evaluate final checkpoints in FP32 with TF32 disabled;
tiny last-decimal differences from the training log are numerical, not different checkpoint choices.
Full-validation moments and fixed-grid comparison: `runs/probes/instrument_blends_s0.{json,npz}`.
The extraction uses `scripts.student_anatomy.extract` on the four named checkpoints, followed by
`blend`/`score` for the preregistered five convex weights; chain intervals use `scripts.layer_probe.bootstrap`.

| Final model | B | Train-holdout P3 | Mean within-class-3 B |
|---|---:|---:|---:|
| Matched LA16 GRU128 | 0.6808882 | not re-evaluated in this comparison | 0.42802 |
| Existing ENS6 GRU128 | 0.6823624 | 0.67076 | 0.42881 |
| Private memories, row clock | 0.6810576 | 0.66934 | 0.42710 |
| Private memories, event clock | 0.6810665 | 0.66986 | 0.42621 |

Event minus row B is **+0.0000089**, chain-bootstrap 95% **[-0.000636, +0.000850]**. Against the
matched LA16 reference, row/event gain only +0.000169/+0.000178, both intervals cross zero. Neither
passes the secondary +0.002 research criterion. Hard-class scores get worse, not better.

A selects 25% new model + 75% existing ENS6 student for both candidates:

| Blend | B | Gain vs ENS6 student | Chain-bootstrap 95% interval |
|---|---:|---:|---|
| Row-memory blend | 0.6824697 | +0.0001073 | [-0.0001347, +0.0003030] |
| Event-memory blend | 0.6824674 | +0.0001050 | [-0.0000389, +0.0002460] |

Removing B chains linked to A leaves gains +0.000111/+0.000120. Both miss the original 0.68436 gate.
The new predictions correlate 0.9966 with ENS6 and 0.9979 with one another, so this trial provides
little useful diversity. Blend holdout evaluation is deliberately skipped because the B gate fails;
individual holdout evaluations did run. No production model is changed.

### Follow-up: selectively freeze recurrent updates

Implemented `scripts/state_intervention.py`, tested and run on the frozen ENS6 student. Feature
state advances exactly on every row; both GRU hidden states may be held according to CURRENT input
changes. First row always initializes. Transition kinds are hierarchical: i0 price; otherwise i0
volume/trade; otherwise i1; otherwise extra-only; otherwise all-quiet. Holding a bucket suppresses
ALL recurrent updates on those rows, not only the named feature channels. Other groups can change
concurrently, so this is row-type sensitivity, not a feature-specific causal attribution.

Four transition-hold modes versus four random controls. Random rates come only from 64 A sequences,
with deterministic per-sequence uniform draws independent of inputs/labels; matching is in expectation,
not by noncausal future counts. A alone selects the best real intervention, including doing nothing.
Evaluate all modes diagnostically on 256 B and 256 train-holdout sequences, with chain intervals.
The selected mode is **unmodified baseline**. No intervention passes the screening gate.

| Suppressed update rows | B paired score change | Random-control change | Actual/random held fraction on B |
|---|---:|---:|---|
| i1 changes without any i0 change | -0.001907 | -0.001684 | 7.63% / 8.37% |
| i0 volume/trade changes without i0 price change | -0.084308 | -0.036504 | 63.14% / 62.83% |
| i0 price changes | -0.024855 | -0.008564 | 29.02% / 28.52% |
| All 112 inputs unchanged | no such rows in samples | no holds | 0% / 0% |

Every nonempty intervention also hurts the train holdout. Its rates differ more from A, so random
rate matching there is imperfect and cannot isolate group effects as cleanly. The largest B damage
comes from withholding updates on non-price i0-change rows, beyond the similarly frequent random
control. This rejects the simple idea that those updates are disposable noise. It does not prove
that a different trained representation cannot help. In particular, the earlier word 'quiet' did
NOT mean that all inputs were unchanged; volume and other channels still deliver new information.

The B subset baseline is 0.698346 and the holdout subset baseline 0.672787. These are sample-composition
scores, **not new full-B improvements**; only paired differences within the same sample are compared.
Artifact: `runs/probes/state_intervention_v1.{json,npz}`, 42.7 seconds for inference/evaluation after
rate fitting. Reproduce with `python -m scripts.state_intervention --run gru128_ens6_e6 --sequences 256
--fit-sequences 64 --batch 32 --out <NEW_REPORT_PATH>`. This out-of-training-distribution diagnostic is
not a submission and does not establish a causal Bayes limit.

## Remaining option order

1. **Exact joint-lattice head: done 2026-10-28, negative.** Support audit (all labels exactly on their
   class lattice; strong joint k0/k1 structure) and a training-only joint head versus a product-model
   control on the ENS6 recipe. Joint B 0.68168, product 0.68159, histogram-label arm 0.68261, reference
   mean 0.68202 (seed range 0.00067). Both lattice heads lower class-3 WP and train holdout (-0.0012 to
   -0.0014); joint structure adds nothing over the product. Details in NOTES.md. Do not revisit label-
   distribution heads on this recipe without a new mechanism.
2. **Mixture-coordinate conditioning and nonlinear structure: partially tested (2026-10-29).**
   The linear input projection can represent an unmixing, but representational equivalence does not
   establish equivalent optimization. Prior two-layer input MLP, depth-convolutional book encoder
   (`la16_book`, an ENS6 member) and OFI inputs gave small or no gains; they do not close every
   input-interaction hypothesis. A new train-fitted fixed block-ZCA screen lost 0.000427 on B against
   its contemporaneous six-epoch control and is rejected. Rank-16 products before recurrent
   compression also lost 0.000412 on B versus ordinary and 0.000212 versus a matched additive
   control. These specific recipes are rejected; their representational families are not closed.
   Protocol and results belong in
   [RESEARCH_20261029.md](RESEARCH_20261029.md). Verify identifiability and held-sequence stability
   before assigning physical queue semantics; require residual predictive value, not reconstruction.
3. **Cheap recurrent capacity with a proven signal benefit.** Factorized/diagonal/selective recurrences
   may change the CPU trade-off, but GRU256's over-budget timing is not a proof all bigger states are
   impossible. Conversely, faster kernels are not accuracy gains, and minGRU/time-constant variants
   already failed. Benchmark actual single-row CPU cost before a long training investment.
4. **Backward-gradient horizon: screen rejected (2026-10-29).** A full ordinary-training audit
   confirmed stale carried state and selected eight replayed chunks using fitting inputs only. The
   matched six-epoch replay treatment then lost 0.000178 on B and 0.000055 on masked all-valid; do not
   advance it. The older 2,000-row-chunk trial halved optimizer updates (3,160 versus 6,320), changed
   supervised normalization windows, and predates ENS6. It did not isolate cross-boundary gradient
   reach at a fixed update cadence. A new frozen-weight diagnostic isolates omitted gradients at
   identical current-weight states and supervised suffixes. All parity controls pass; however, only
   three of six early-checkpoint windows meet the 10% block-difference threshold, below the
   predeclared four. The signed aggregate passes, and final-weight effects persist, but neither
   rescues failed early eligibility. No overlapping-backward treatment advances on this evidence.
   This rejects the screening decision, not all possible gradient-horizon improvements. Evidence:
   [state replay](RESEARCH_20261029_STATE.md) and
   [gradient screen](RESEARCH_20261029_GRADIENT.md).
5. **Chunk loss normalization: screen rejected (2026-10-29).** A full fitting-population
   denominator changes the early checkpoint's signed input/GRU gradients by only 0.64-0.83%
   after removing one shared scale, below the predeclared 5% threshold. Both half-cohort
   checks also fail. All 320 early/final chunk controls pass; final-weight effects cannot
   rescue failed early eligibility. No normalization training advances. Separately, the
   new B-only all-row reporting confirms the existing train-label candidate's local gain
   after excluding known A-linked sequences. Neither result establishes public transfer.
   Evidence: [normalization screen and B evaluation](RESEARCH_20261029_NORMALIZER.md).
6. **Refreshed-teacher increment retention: continuation screen rejected (2026-10-29).**
   Two chain-disjoint fitting cohorts and three paired seeds retain a mean coefficient
   of 0.329-0.340 along the new teacher direction, after affine effects are removed.
   The deficit exceeds measured seed projection noise, but only one seed meets all
   directional/error-fraction criteria in each cohort/target cell. No continuation
   advances. This identifies a missing direction, not recoverable validation gain
   or a universal capacity ceiling. Evidence:
   [paired retention diagnostic](RESEARCH_20261029_RETENTION.md).

Do not repeat generic mixup, an event-prediction auxiliary, a wider GRU, a class-only fine-tune,
new marginal histogram bins, or static sequence-summary calibration without a genuinely different
mechanism and control. Keep the scheduled seed/label-stage transfer experiments unchanged; they
are measurements, not the central winning strategy.

## Readout mathematics

For Z = clip(Y,-2,2), S = scored eligibility and causal information H, the squared-risk optimum is
`E[S |Z| Z | H] / E[S |Z| | H]`. It is also the population weighted-Pearson optimum up to positive
affine transformations under nondegeneracy, with clipping qualifications. Ordinary magnitude-
weighted MSE already targets it. A joint ordinary density can derive each target's ratio; a
magnitude-weighted marginal density must instead use its ordinary expectation, not weight twice.
Rotating to sum/difference coordinates or modeling target covariance creates no additional observed
information at prediction time. Any benefit is optimization, regularization or representation.

## Primary research and applicability limits

- [Aicher, Foti and Fox, adaptive TBPTT](https://proceedings.mlr.press/v115/aicher20a.html): provides
  a mechanism for measuring truncation bias rather than assuming a chunk length is sufficient.
  Theory relies on gradient-decay assumptions; task evidence is synthetic/language, not this contest.
- [Hewitt and Liang, probes with control tasks](https://aclanthology.org/D19-1275/): probe capacity
  can create apparent representational knowledge. This motivates matched controls and limited claims.
- [Orvieto et al., Linear Recurrent Unit](https://arxiv.org/abs/2303.06349): diagonal recurrence,
  stable initialization and normalization can retain long-sequence capability efficiently. No evidence
  that this financial task needs that memory or that an implementation meets its CPU budget.
- [Gupta et al., diagonal linear RNNs](https://arxiv.org/abs/2212.00768): their synthetic tests also
  expose weaknesses in context-dependent sequence manipulation. A long memory is not sufficient.
- [Gu and Dao, Mamba](https://arxiv.org/abs/2312.00752): input-dependent state selection is a useful
  design principle, not a recommendation to transplant a large model or GPU throughput claim to
  single-row CPU scoring.
- [Imani et al., histogram regression](https://arxiv.org/html/2402.13425v2): reports optimization
  benefits of distributional training, not creation of extra predictive information. Existing local
  negative histogram trials take precedence over general benchmark optimism.
- [Prata et al., LOBCAST](https://link.springer.com/article/10.1007/s10462-024-10715-4): fifteen models
  lose performance under new data conditions. Physical-LOB trend classification differs from the
  anonymized weighted regression task, but the transfer warning is directly relevant.
- [Kuchaiev and Ginsburg, factorized/grouped LSTMs](https://arxiv.org/abs/1703.10722): demonstrates
  a compute/representation trade-off in language modeling, not a measured local accuracy gain.

Evidence retrieved through the MultiLLM gateway. Two broad context queries returned irrelevant
cached material and were excluded; focused gateway Exa retrieval supplied the primary sources.
Some fetched pages exposed only abstracts/partial text. The earlier competition-page crawl returned
empty content. A subsequent 2026-10-29 retrieval verified the official rules, FAQ, data overview and
public leaderboard; see [RESEARCH_20261029.md](RESEARCH_20261029.md) for the dated snapshot and gap.
No competition code/data, participant solution or credentials were included in searches.
No external dataset was downloaded or used, and no paid Alexandria execution occurred.

## Verification and scope

Earlier state-intervention full suite: **446 passed**, two existing warnings (non-writable NumPy input in metric scoring;
LightGBM sliced-array copying), 190 s under `blade-testlock` with two CPU compute threads. New state
probe adds 17 tests. An initial full-suite run exposed test-order-dependent TF32 settings in its CUDA
parity test: the test now explicitly matches the CLI's TF32-disabled evaluation and restores prior
settings. No numerical tolerance was relaxed; the complete rerun passes. New diagnostic files pass lint.
The opt-in instrument-memory model/train flags and export rejection are committed; default behavior
and existing checkpoint compatibility are tested. No old checkpoint or submission was overwritten,
no candidate was submitted, and nothing was pushed.

The subsequent conditioning/input-interaction round passes **514 tests** with the same two warnings
at code `4ca612b` (217.56 s). Its passive 400-update diagnostic confirms early-training recurrent-state
mismatch, without establishing a held-out benefit from replay. The top-three objective remains
unachieved; no new candidate qualified. See [RESEARCH_20261029.md](RESEARCH_20261029.md) for raw
receipts, primary sources, rejected screens and the remaining measurement.

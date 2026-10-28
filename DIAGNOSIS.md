# Bottleneck investigation — 2026-10-28

## Decision

Optimize for a prize-winning improvement, not preservation of a non-prize rank. Keep the current
production artifacts immutable while using bounded, falsifiable experiments to choose a redesign.
There is no measured winning replacement yet. The best recorded public recipe remains
`gru128_ens6_ftall` (0.66404; independent seed 0.66403). These two scores do not estimate the full
seed-noise distribution, and the public/private relationship is unknown.

The first executed direction is a gradient-allocation and intermediate-representation audit. Both
have now run. Neither found a material correction worth deploying. Do not turn their negative
results into a universal causal ceiling, or spend another broad loss/readout sweep on these recipes.
The next discriminator is recurrent-state dynamics: distinguish useful innovation memory, elapsed
quiet time, and cross-instrument processing. The controlled instrument-memory architecture below is
now implemented and verified. Rather than infer memory utility from off-distribution state resets,
test its event clock against an otherwise identical row-clock model. Cancellation was requested for
the still-pending read-only architecture audit; no unreturned conclusions were used.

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

### Confirmed audit issues that do not explain the best model

- Pure `--loss corr` calls `weighted_corr_loss(p, yy)` without the configured row weights
  (`connectome/train.py:628`). The best recipe uses MSE. This unused-path bug remains recorded,
  not promoted as a performance explanation and not silently changed in this investigation.
- `best.pt` uses all-valid selection unless `--train-on-valid A`; all-valid fine-tuning also
  evaluates on its own training labels (`connectome/train.py:695`). All new probes explicitly use
  `last.pt` and refuse adapted checkpoints in the layer study.
- Multi-source scheduler length floors the combined count while batching floors each source
  separately. This can leave the schedule slightly short of its intended endpoint; it does not
  affect the single-source baseline replay.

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
A state-freezing probe remains an option if both models fail, but held-state counterfactuals are
out of the trained distribution; rate-matched disruption controls are necessary, and GPU runtime
has not been measured. Zero additional training does not mean negligible execution cost.

## Remaining option order

1. **State/innovation intervention, then a selective structural redesign.** Measure the effect of
   keeping or replacing recurrent state at real sequence positions, while preserving the feature
   state. Compare i0-price, i0-volume/trade and i1 innovations separately; quiet is not no information.
   A useful effect must exceed a matched disruption control and repeat across independent sequence
   groups. Gate saturation or short sensitivity alone does not prove needed information is missing.
   A dual-clock or per-instrument branch is a candidate only if this supplies evidence; the old
   i0-clocked branch added after a mixed first GRU is not a comprehensive test, but its failure matters.
2. **Exact joint-lattice head as a bounded structural experiment.** Rebuild the missing tick/support
   audit first. Compare joint versus independent exact-lattice distributions with equal inputs,
   parameter budgets and regularization. Current generic marginal histograms already failed; a
   distribution does not add information by itself. The head must help hard-class tail direction,
   not merely likelihood, zero-label accuracy or lattice rounding.
3. **Recover nonlinear structure from mixture coordinates.** Verify identifiability and held-sequence
   stability before guessing queues or symmetries. Linear unmixing alone is already spanned by the
   input projection. Compare any recovered nonlinear features with PCA/random-rotation and equal-
   capacity raw-feature controls; require residual predictive value, not just reconstruction quality.
4. **Cheap recurrent capacity with a proven signal benefit.** Factorized/diagonal/selective recurrences
   may change the CPU trade-off, but GRU256's over-budget timing is not a proof all bigger states are
   impossible. Conversely, faster kernels are not accuracy gains, and minGRU/time-constant variants
   already failed. Benchmark actual single-row CPU cost before a long training investment.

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
Some fetched pages exposed only abstracts/partial text. The competition-page crawl returned empty
content, so this investigation does not independently re-verify the prize structure or current
leaderboard. No competition code/data, participant solution or credentials were included in searches.
No external dataset was downloaded or used, and no paid Alexandria execution occurred.

## Verification and scope

22 new diagnostic tests pass. Full suite: **409 passed**, two existing warnings (non-writable
NumPy input in metric scoring; LightGBM sliced-array copying), 193 s under `blade-testlock` with
two CPU compute threads. New files pass project lint. Production training, export and submission
code were not modified; no new submission was made; no remote was pushed.

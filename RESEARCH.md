# Research directions and evidence

Checked 2026-10-27. Local measurements are in [NOTES.md](NOTES.md). Public write-ups from other
competitions are useful hypotheses, not evidence that the same gain transfers here. Do not consult
other Alpha Connectome participants' unpublished solutions or upload this project's code/data.

## Deep research round (2026-10-27): four independent sources, synthesis and status

Sources: ChatGPT Deep Research (prompt contained only the public problem description and generic
questions) and three research agents (privileged distillation; finished competitions; anonymized
structure and label-free shift). Full cited reports are local-only, git-ignored:
runs/research/{chatgpt_deep_research,privileged_kd,competitions,shift_structure}.md.

Consensus: the remaining causal-student gains are refinements, each estimated at +0.0005-0.001 B with
low odds of clearing the +0.002 gate. Our lookahead sweep (LA8 0.6792, LA16 0.6809, LA32 0.6808, LA64
0.6793) has the rise-then-fall shape that [Yang et al. 2022](https://arxiv.org/abs/2209.08754) prove for
privileged-feature distillation: too informative a teacher produces targets that are noisy from the
student's side. Changing the scalar target (horizon, blends, ensembles, moments, histograms) looks
exhausted; what remains is more teacher-consistent samples, more supervision per row, or shared
representation. Ranked untested ideas, with the strongest evidence each source found:
1. Hidden-feature distillation through training-only nodes, with a lookahead curriculum
   ([PKD for online action detection](https://arxiv.org/abs/2011.09158): direct full-teacher KD 62.72 vs
   61.65 baseline; auxiliary nodes + curriculum 64.45, teacher 66.91;
   [streaming ASR via auxiliary non-streaming layer](https://arxiv.org/abs/2308.16415): 12.8 -> 10.7 WER
   while plain output KD worsened to 13.3). Our output KD already works (+0.0058 over labels), so
   expect much smaller increments than these papers.
2. Consistent teaching ([Beyer et al. 2022](https://arxiv.org/abs/2106.05237)): run the frozen LA16
   teacher online so augmented inputs (event thinning, jitter, sequence mixup) get recomputed targets,
   with a long schedule. Earlier density augmentation used fixed labels that became inconsistent.
3. Shared-weight dual-mode training ([dual-mode ASR](https://arxiv.org/abs/2010.06030): streaming
   test-other 10.0 -> 8.5 WER) with a zero-future control, since
   [Provodin et al. 2024](https://arxiv.org/abs/2408.14319) attribute TRAM-style gains to architecture.
4. Separate smoothed-target experts fused and distilled ([Jane Street 8th](https://github.com/evgeniavolkova/kagglejanestreet/blob/master/solution.md):
   +0.0011 CV, conditional on online learning).
5. Late-checkpoint weight averaging and weight-correct mixup ([Predictorium 43rd](https://github.com/londrwus/solution_wunderfund):
   +0.005-0.010 and +0.003, weak evidence). Our weight EMA 0.999 gave no final-epoch gain.
6. Label-free backcasting adaptation ([SAF](https://arxiv.org/abs/2202.02403): G-Research crypto MSE
   -3.8% for LSTM); the best direct finance evidence for test-time adaptation, but costly on one CPU.
Tested locally the same day and negative (NOTES.md): per-sequence reliability scaling, causal prediction
smoothing, instrument-swap augmentation, static sequence-summary level features, A-selected ensembling
beyond +0.0021. Not supported by the sources: DANN (no IC gain in AdaRNN's finance comparison), TENT /
BN-statistics refresh, teacher-assistant chains (ours is an information gap, not a capacity gap),
student-friendly teacher regularization (reduces to target blending for MSE, already tested).
Largest transferable competition gains came from representing common market state and better
supervised problems (Ubiquant 1st, contemporaneous cross-sectional means +0.013 CV), not new cells.

## Privileged teachers: the strongest new local result

A teacher can use future training inputs without requiring future inputs in the submitted student.
Our causal GRU trained on a limited-lookahead TCN's predictions improves substantially over the same
GRU trained on labels. Four-epoch LA32 student: all-valid 0.68755, B 0.68080; six-epoch LA16 student:
0.68797 / 0.68089. Direct-label GRU: 0.68217 / 0.67511. This does not establish a causal ceiling.

Relevant literature:
- [TRAM: Learning Using Privileged Information](https://arxiv.org/abs/2202.09244): separates privileged
  training information from inference-time information. Our target distillation is not a reproduction
  of TRAM's architecture or objective.
- [Privileged-information study](https://arxiv.org/abs/2303.01806): very predictive privileged information
  need not produce the best deployable model. Here LA64 is a better teacher than LA32 but a worse student.
- [Streaming speech with non-streaming teacher supervision](https://arxiv.org/abs/2308.16415): another
  setting where a deployable causal model benefits from training-only future context.

Follow-up results: six-epoch LA16 seed 1 finishes at all-valid 0.68778 / B 0.68104, close to seed 0's
0.68797 / 0.68089. Valid-A fine-tuning plus the base's A-fit conditional readout reaches B 0.68417,
versus 0.68101 for the previous T12 GRU pipeline. LA32 teacher during fine-tuning also beats T12 in the
controlled LA32 comparison. See NOTES.md for conditional bootstrap intervals and evaluation caveats.

Next discriminating tests:
1. Measure public transfer separately for a train-only student and the full calibrated pipeline.
2. Teacher averages have now been tested without clearing the gate: neighboring-horizon blend B
   0.68097, independent longer-trained LA16 pair 0.68167. Fit-versus-heldout teacher diagnostics show
   small, uncertain WP gaps (about 0.0012-0.0037, all intervals cross zero). Cross-fitting remains
   untried, but a large memorization explanation is not supported strongly enough to prioritize it.
3. Replicate the full fine-tune/readout pipeline; only the train-only stage currently has a matched seed.
4. Submit only the ordinary recurrent student, never the TCN or future-row feature construction.

## Representation/objective tests (no promoted result yet)

The next batch is deliberately broader than fine-tune tuning:
- **Spatial book encoder:** two shared depth convolutions see bid/ask price/size coordinates and their
  differences separately for both instruments, then add a learned projection to the ordinary GRU input.
  This tests spatial interactions before temporal compression. Depth is not a time axis. Physical OFI
  reconstruction is not assumed. A successful model still needs a matching CPU runtime or distillation.
  **Correction (later structure analysis, NOTES.md):** each 11-column block is a set of mixtures whose
  columns all change together, not ordered levels. The tested convolution therefore ran over an arbitrary
  mixture axis; its +0.0008 B is not evidence about book-depth geometry. The same applies to the
  position-paired ordinal-flow features below.
- **Distributional auxiliary supervision:** integrated Gaussian-bin targets on [-2, 2], with tails
  absorbed by endpoint bins. The auxiliary head predicts 64 bins for each target, alongside the ordinary
  teacher-MSE head; compare label distributions with distributions around teacher predictions. This is
  an auxiliary representation experiment inspired by [HL-Gauss](https://arxiv.org/abs/2403.03950), not a
  full reproduction of replacing the deployed regressor with a histogram-mean predictor. The auxiliary
  branch is absent during inference and export parity is tested.
- **Magnitude-weight separation:** the original distilled objective is E[|Y| P (f(Xpast) - T(Xcontext))^2].
  Replacing |Y| with |T| or 1 while fixing P and the target loses about 0.00756 / 0.00178 B respectively.
  Keep true-label weighting as the reference. A teacher solving a weighted problem does not imply that
  the student's real-label weights are double counted: under ideal nested context they preserve the
  metric-weighted conditional mean. The failed alternatives are not evidence against proper importance
  weighting; expected absolute label magnitude is generally different from absolute teacher mean.
- **Teacher averaging:** preregister a neighboring-horizon/causal blend and an independent-seed average,
  rather than searching blend coefficients on B. The new seed teacher is also trained longer, so its
  effect is not a pure seed ablation.
- **Nonlinear residual readout:** the independent CPU experiment finished negatively: B 0.68091325
  versus the bare GRU 0.68088838 and existing ridge head 0.68307958. Two shallow-tree configurations were
  selected entirely inside A; B was evaluated after serializing final heads. This differs from the old
  event-held raw-feature GBDT, but still gives no useful gain. Do not integrate this tested tree readout.

Additional primary-source motivation:
- [Takamoto et al., regression knowledge distillation](https://arxiv.org/html/2002.12597) separates noisy
  labels and teacher predictions in a multi-task formulation and studies teacher-based outlier rejection.
  Our label-distribution auxiliary head tests a related separation, not the paper's exact TOR loss.
- [How Is Uncertainty Propagated in Knowledge Distillation?](https://arxiv.org/html/2601.18909) studies
  averaging teacher responses and variance-aware transfer. Deterministic models with different horizons
  or seeds are not guaranteed to satisfy its noise assumptions; the local experiment must decide.

The first capacity trial completed: GRU192 with LA16 targets reaches all-valid 0.68901 / B 0.68172,
only +0.00083 B over the matched 128-wide reference. It is not promoted. This is a negative promotion
decision for this tested capacity change, not a conclusion that architecture cannot improve.

The book encoder reaches B 0.68168; label-histogram auxiliary supervision reaches 0.68194. Neither
clears the gate. An A-only blend of the latter's point output and histogram expectation reaches 0.68255
(A-selected histogram strengths 0.5 / 0.75), only +0.00061 over its point head, with a conditional paired
95% interval crossing zero. It is also not promoted; no alternate histogram runtime was exported.

Next, two preregistered direct histogram regressors remove the point-MSE objective entirely and train
with weighted Gaussian-bin cross entropy. Their actual forecast in both training and evaluation is the
expected bin midpoint. One fits LA16 targets, one real labels; both use 64 bins, sigma 0.1 (matching the
auxiliary-head setting), six epochs, and unchanged true-label/P3 weighting. This is a direct-distributional
objective test rather than another auxiliary-loss weight sweep. CPU export explicitly rejects the new
readout mode until a matching runtime exists. Both runs have finished: LA16-target direct regressor B
0.67862 versus the ordinary-MSE student's 0.68089, and real-label control B 0.67493. Neither is promoted;
do not implement a new histogram runtime on these results.

## Expected-magnitude distillation: completed without promotion

Let Y be clipped to [-2, 2], W=abs(Y), X the student's causal history, and U=(X,Z) a hypothetical teacher
context containing X plus privileged future information. Define A(U)=E[W|U]. For any fixed T(U), the
A-weighted T-target gradient is the conditional expectation of the actual-W-weighted gradient, since
f(X) and T(U) are known given U. With unnormalized loss or a fixed/population denominator it has the
same population expectation with less conditional weight noise; random minibatch normalization does
not guarantee that identity. With ideal T(U)=E[WY|U]/A(U), the causal optimum is E[WY|X]/E[W|X]. The common
causal P3 row factor cancels conditionally on X. This is an algebraic motivation, not an empirical gain or a claim
that the tested finite-window teacher satisfies the assumptions.

A distribution teacher trained with **row-weighted, not abs(Y)-weighted**, Gaussian-bin CE can estimate
ordinary conditional label probabilities q. Midpoint moments then give A=sum(q*abs(c)) and
T=sum(q*abs(c)*c)/A. Contrast two causal students with exactly these same T targets: actual abs(Y)
weights versus predicted A. This differs from both direct histogram student training and the failed
abs(T) heuristic. In particular, symmetric uncertainty can yield T=0 but positive A.

The fixed protocol is lookahead 16, 64 bins, sigma 0.1, two teacher epochs, then six student epochs,
alpha 1, unchanged GRU128 and P3 settings. Finite teacher context (not all recurrent history), learned
density error, Gaussian smoothing, binning, in-sample fitting and finite-batch weight normalization can
break exact equivalence in practice. Source commit a71f50a passes the full CPU suite (185 passed,
3 CUDA skips), GPU-available focused suite (64 passed), and full-batch real-data GPU integration smoke.
The teacher and paired-target producer completed successfully: all-valid teacher WP 0.74954504,
training-only future context, never a candidate. Every published packet block passed shape, dtype,
finiteness and range checks. On the fixed 400 train holdout sequences, expected magnitude correlates
about 0.481 with abs(Y), with MSE about 0.318 versus 0.413 for a fit-period constant; these use P3 row
weights, not official scored-mask WP, and calibration is imperfect. Both six-epoch causal students have
finished: actual-label-weight control all-valid/B 0.68796755/0.68027175, expected-magnitude treatment
0.68810338/0.68066413. The +0.00039238 B matched difference is small and unreplicated; treatment still
scores below the original LA16 reference, and neither clears 0.68289. Do not spend on their calibration/export or promote the stronger
teacher score as a student gain. This tested approximation failed the promotion criterion, not the
conditional-moment identity or every possible uncertainty-aware method. State: runs/moment_round.json;
final report: runs/probes/moment_students_final.json. The future-context density teacher is never submitted.

All student trials use six epochs and the same train-only protocol. Promote a final B score >=0.68289
before spending on calibration/export. Teacher-only future-context scores are not student gains. The
aspirational target is 0.70 B, but the trial setup is not a promise of achieving it.

## Parallel recurrent memory and ordinal flow: completed without promotion

Outcome: minGRU4 B 0.68100 (ordinary gates) and 0.68033 (2-512 retention init) against reference
0.68089 and gate 0.68289. OFI 0.68146. The cell and memory-initialization changes do not move the plateau.

- [Were RNNs All We Needed?, v3](https://arxiv.org/html/2410.01201v3), Appendix B, gives a minimal
  recurrence h=(1-z)*h_prev+z*g(Vx), where z depends on current input rather than previous hidden state.
  Positive g permits log-space parallel scans in training and the same causal update during streaming.
  We will test four residual pre-normalized width128 blocks rather than another GRU width change.
  A matched variant initializes retention times across 2-512 rows. Input/output projections should keep
  parameters near GRU128x2; actual counts and speed must be measured. The paper is not finance evidence.
  Carried state is already materialized: applying log_g to h_prev rather than taking its true log would
  alter streaming state. Correct zero handling, finite gradients, prefix/chunk and rowwise tests are
  required. Scan arithmetic must remain float32 or better under BF16.
- [Cont, Kukanov and Stoikov](https://arxiv.org/html/1011.6402v3), section 2.1, and the
  [multi-level extension](https://arxiv.org/html/1907.06230v2), section 3.1, define signed queue changes
  from four current/previous bid/ask price indicators and sizes. Our helper follows the event cases at
  all 11 levels per instrument, but substitutes sigmoid(size coordinate) as a positive bounded proxy.
  Within-column ordering may survive monotone price transforms; clipping can hide events. Separately
  transformed sizes are not recovered shares/contracts, so this is an ordinal-flow feature, not exact
  physical OFI. The papers' contemporaneous-impact regressions do not demonstrate predictive gains here.
  Helper 4509afc and opt-in model integration now pass 30 flow tests including a clipping negative
  control, full-model prefix/chunk/rowwise checks, checkpoint loading, and an export guard. A real-data
  batch128 CLI smoke passes, with no quality inference from its tiny validation subset.
  **Correction:** the later structure analysis shows that the assumed level/side column positions are
  mixtures, so these are position-paired mixture comparisons rather than Cont-style per-level flow. The
  six-epoch result (B 0.68146) stands as a measurement of that transform only.

Fixed recipes: two four-layer minGRU variants (ordinary gates versus multiscale initialization) and one
original GRU with 22 extra ordinal-flow features. All use original LA16 targets, true-label/P3 weights,
alpha1 and the same six-epoch train-only protocol. Before any new B evaluation, select BF16 for both
minGRUs only if finite-gradient/float32-scan checks pass and synthetic full-step speed beats FP32 by
at least 20%; otherwise use FP32. Feature GRU remains FP32. Initial minGRU source 78a23d1 passes 41 new
numerical/causality tests but is about 8x slower than GRU2 in batch16/T1000 forward+backward timing:
160.020 ms FP32 / 159.312 ms BF16 versus 20.327 ms GRU FP32. That initial log scan needed FP64 to pass
the numerical checks. A bounded direct affine-scan replacement (6ede4cb) then passes 47 tests with no
weakened tolerances and improves batch16 full-step FP32 timing from 163.85 to 49.50 ms. BF16 fails the
20% speed-benefit rule; both trials use FP32. However, full batch128 still peaks at 8.68 GiB and one CLI
training batch takes 29.97 s. Exact sequence microbatching (d8e593a) shares each target's full-batch
weight denominator across eight micros16, preserving effective batch128 and one optimizer/scheduler
update per original chunk. CPU-double loss/gradient/AdamW equivalence, CUDA gradients, compact state,
and an actual count of 20 optimizer updates pass. CLI smoke time falls to 8.88 s and peak allocation to
3.63 GiB, but changing shared load prevents treating this as a guaranteed whole-fit speedup.

Final combined suite: 288 passed, no skips, two existing warnings. The OFI six-epoch trial finishes at
all-valid/B 0.68800045/0.68146458, +0.00057699 B but below the gate; no calibration/export work is
justified. Both full minGRU variants are now running through persistent resource-limited queue
workers, FP32/micros16, after real-data and CLI checks. State: runs/architecture_round.json. Keep the
same final-epoch promotion gate and block unsupported CPU exports; implementation/performance gains
are not model-quality gains.

## Period adaptation and conditional readouts

The train-vs-valid classifier separates sequences with AUC about 0.979. This is evidence of covariate
shift, not proof of a particular chronology or of the test distribution. Sequence IDs do not provide
an established ordering in time. B is a random half of valid, not a future period.

- [Jane Street 2024 eighth-place write-up](https://github.com/evgeniavolkova/kagglejanestreet/blob/master/solution.md)
  motivates delayed-label updates and mixing historical replay into new-period adaptation. Unlike that
  setting, we do not receive target labels at inference. Recent-period replay is not the same as simply
  repeating valid sequences in a full historical training run.
- [DRW 13th-place implementation](https://github.com/justpqa/drw-crypto-market-prediction) motivates diverse
  historical training windows. A valid test here first requires actual chronology; sorting anonymized
  sequence IDs is not a substitute.
- [Predictorium public solution](https://github.com/londrwus/solution_wunderfund) discusses complementary
  training sets and robust blends. Our one-CPU time limit makes distillation or weight averaging more
  practical than a large inference ensemble.
- [Temporal Routing Adaptor, KDD 2021](https://arxiv.org/abs/2106.12950) motivates several small regime heads.
  A router must use only causal input summaries; the paper's error-based signals may not be available here.

Already tested locally: a stateless conditional ridge readout adds roughly +0.0015 B after valid-A
fine-tuning. The same feature basis fit on train holdout does not help, so it looks like period
calibration rather than a demonstrated general representation improvement. It must be retested on the
lookahead-distilled students rather than assuming its gains add. Joint training was worse than the
frozen post-hoc readout. Historical replay at one previously tested ratio was also worse.

## Delayed-label proxies: promising oracle, unsuccessful reconstruction

- [TAFAS, AAAI 2025](https://doi.org/10.1609/aaai.v39i17.33965) and
  [DynaTTA](https://openreview.net/pdf/ffb1f549a5bd198c6e20071241d29260bbbf997a.pdf) use partial observations
  or delayed labels for test-time adaptation. These are not automatically available for our target.
- [Optiver first-place write-up](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution)
  is another example where forecasting and new information arriving during inference interact.
- [Predictorium reconstruction example](https://github.com/msrishav-28/wunder-fund-LOB-fairy-predictorium)
  motivates testing whether past labels can be approximated from newly observed inputs.

Our true delayed-label oracle has substantial gains at delay 16 or 64, but using reconstructed labels
makes every correction in the tested grid worse. The original LA16 probe was followed by stronger
LA64/LA256 labels (sample correlation 0.82581 / 0.93492), restricted to causal availability delays >=64 /
>=256 respectively. Even their best tested deltas are negative, -0.00340 / -0.01075 on the same 400-B
sample. Better reconstructed-label correlation alone does not validate an online correction mechanism.
True labels remain a diagnostic only; never put them or current/future validation targets into submitted
inference. These failures reject the tested reconstructors and fixed bias/affine updates, not all learned
online adaptation.

## Representation changes still worth discriminating

- [Deep Order Flow Imbalance, Kolm, Turiel and Westray](https://doi.org/10.1111/mafi.12413): motivates
  order-flow representations rather than arbitrary backbone depth. Here each column was transformed
  separately, so physical price/volume relationships are not recovered. Test approximate signed
  event/volume interactions against the raw-feature baseline; do not claim they are exact OFI.
- [DAIN](https://arxiv.org/abs/1902.07892) and
  [BiN](https://doi.org/10.1109/icpr48806.2021.9412547): adaptive normalization. Published LOB classification
  results are not evidence for gains on this anonymized weighted-regression task. Simple recomputed input
  statistics already failed locally; any new normalization must preserve causal prefix equivalence.
- [HL-Gauss](https://arxiv.org/abs/2403.03950) and
  [histogram-loss regression](https://arxiv.org/abs/2402.13425): alternative target/loss representations.
  Auxiliary and both direct histogram student objectives have now finished without a promoted result.
  The ordinary-density teacher/moment-weight experiment above is a separate hypothesis.
  Finance-specific evidence for its transfer is missing.
- [DRW winning solution](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st)
  and [Ubiquant third-place write-up](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/hyd-3rd-place-solution-5-seeds-ensemble-transforme)
  motivate metric-aware losses. Our corrected weighted MSE + Pearson fine-tune was neutral; this is not
  a reason to spend another broad hyperparameter sweep on that exact setup.

## Lower-priority ideas and negative evidence

- [SSA, ICLR 2025](https://arxiv.org/abs/2410.03263): our closed-form subspace-alignment probe changed B by
  at most about 0.0001. It is not the exact published method. Whole-B feature statistics are transductive
  diagnostics, not causal per-sequence inference. Constant shifts of a linear readout are mostly invisible
  to Pearson unless clipping changes.
- [Temporal weight extrapolation](https://doi.org/10.18653/v1/2024.acl-long.141) and
  [counterevidence](https://arxiv.org/abs/2509.23487): a cheap experiment once fine-tunes are stable. B cannot
  validate a claim about chronological extrapolation because A and B share a period.
- [Numerai neutralization diagnostics](https://forum.numer.ai/t/model-diagnostics-feature-exposure/899):
  improved stability need not improve mean correlation; not an obvious fit for this leaderboard metric.
- [LOBCAST](https://arxiv.org/abs/2308.01915), [TLOB](https://arxiv.org/abs/2502.15757), and
  [Wild-Time](https://arxiv.org/abs/2211.14238): complex architectures and generic domain generalization
  are not reliable substitutes for measuring distribution-shift robustness. This is a prioritization
  argument, not proof that better architecture is impossible.

## Evaluation discipline

All reported B gains are from a repeatedly used research holdout. Paired sequence-bootstrap intervals
condition on the selected model and omit model-selection uncertainty. Five train-only public scores
suggested a roughly 0.028 all-valid-to-public offset; that is descriptive, not a fixed conversion or a
guarantee that local 0.70 wins. Production fits using all valid labels have in-sample valid scores and
must never be presented as held-out improvements. Keep at least one clean train-only submission to
measure whether the new distillation mechanism transfers independently of calibration.

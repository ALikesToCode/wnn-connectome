# Event-anchored bounded-evidence target belief adapter

## Recommendation

**Keep this as a small, conditional architecture pilot—not a replacement champion and not a claimed score gain.** The useful hypothesis is that explicitly separating a piecewise-constant *target* from its continuously changing *estimate* can help the optimizer use evidence arriving during i0-price plateaus. A zero-initialized residual adapter preserves the current model before training; a matched row-prior-clock control can reject the structural hypothesis cheaply.

This is an inductive-bias experiment. A sufficiently trained GRU could implement this computation already. No supplied evidence demonstrates missing conditional information, a new competition-score gain, or a route to 0.80. Semantic/cache checks and properly isolated evaluation precede fitting.

Delivered here: PyTorch reference, a vectorized differentiable prefix-scan path, independent NumPy/Numba streaming implementation, contract tests, fabricated failure example, and a read-only real-loader/checkpoint fitting bridge. The original repository is not modified. Real competition data, trained checkpoints, GPU throughput, production export, and actual EPYC scorer timing were not available to this worker.

## Why this is not a renamed closed experiment

Repository below means `experiment_work/wnn-connectome-research-next-event-residual-20261031-57560a9/wnn-connectome-research-next-event-residual-20261031`.

| Existing receipt | What was actually tested | Difference here; what remains negative evidence |
|---|---|---|
| `NOTES.md:68–72,89–92` | Labels do not change without i0-price change; holding predictions drops .67771→.58922. | Hold only an event-origin prior, **never the output estimate**. i1, non-price inputs, and survival/current context update evidence continuously; base GRU still runs every row. These facts alone do not imply a useful filter. |
| `NOTES.md:165–168`; `model.py:184–190,365–372` | An i0-price-clock GRU over already-mixed first-layer states gave .67102 versus .67511 reference. A row-clock main branch already remained active. | We do not claim “keeping a row branch” is new. This adapter represents a two-dimensional absolute-target belief, an event prior, and bounded replaceable observation evidence—not another generic event GRU. |
| `NOTES.md:963–1041`; `model.py:373–388` | Two instrument-private GRU48s before shared compression; event and row variants .681066/.681058; clock delta .00000886, CI crosses zero. Suppressing whole-state non-price updates was harmful. | We retain all base updates. The persistent quantity is a target-coordinate prior, not instrument hidden memory; observation slots are low-dimensional target estimates and effective information weights. It may still be redundant with learned GRU memory. |
| `NOTES.md:1044–1104`; `connectome/lattice.py` | Training-only joint-lattice CE auxiliary, unchanged deployed readout. Joint .68168, independent .68159; failed guards. | No lattice CE, sum/difference-head relabeling, discrete support, label-derived class, or new joint-target claim. This is stateful inference with an explicit observation/prior separation. A probabilistic-looking head by itself is not the hypothesis. |
| `RESEARCH_20261031_EVENT_TARGET_RESULTS.md:24–63`; `event_target_learning.py:78–111` | Fixed scalar signed-event feature and linear target-residual calibration; candidate −.006671 B versus backbone and −.000109 versus state-only. | We do not rerun that feature/calibrator. Baseline is frozen and exactly preserved at zero gate; the branch maintains recurrent absolute-target evidence and learns directly under the competition-target training objective. The earlier failed residual calibration is a serious warning against assuming branch fitting transfers. |

The residual itself is **not** plateau-constant: `y−p_base,t` changes as the base prediction changes. Anchoring that residual without subtracting the base-prediction increment would encode the wrong invariant. This model anchors an *absolute-target* prior and forms the residual only at its final output.

## Model specification

Inputs on row t: raw `x_t∈R^112`, current final backbone feature `h_t∈R^128`, and raw prediction `p_t∈R^2`. Backbone state updates on every row, including warm-up and rows not requiring an emitted prediction. New sequence resets every state below. No labels, mask, sequence identity embedding, future distance, completed-sequence statistic, external data, or cross-sequence state enter inference.

Define `e_t = any(x_t[0:22] != x_(t−1)[0:22])`, with the first row initializing the prior. First-row differences are zero. Causal prefix context consists of a .99 EMA of observed i0-price changes, i1 changes, and `log1p(mean(abs(i0-price difference)))`, plus log age since the most recent **actual price event**. These are prefix statistics, not a full-sequence regime/class assignment. There is no latent tick-class lookup.

The 358-dimensional context is `[normalized raw, normalized differences, h, clip(p), prefix_context]`. Raw/difference normalization is copied from the frozen checkpoint; normalized inputs are bounded to ±8. A width-16 tanh encoder feeds 20 outputs: prior mean (2), prior strength (2), four observation means (8), and four observation strengths (8).

For each target coordinate independently:

```
u_t = 2 tanh(prior_mean_logit_t)
lambda0_t = .25 + .75 sigmoid(prior_strength_logit_t)
c = .5 sigmoid(bridge_parameter)

anchor_t = c belief_(t−1) + (1−c) u_t       if e_t
         = anchor_(t−1)                     otherwise
```

At sequence start `c=0`; anchor precision is refreshed at the same transition and held between transitions. The four evidence slots are i0 non-price columns 22:52, i1 columns 52:104, anonymous columns 104:112, and survival/current context. Each price event refreshes all slots for the new target interval. Otherwise each of the first three slots refreshes when its own raw group changes; the fourth refreshes **every row**, even for an identical feature row. Thus elapsed survival/current context is not discarded. Each slot stores a proposed mean `v_c=2 tanh(logit_c)` and strength `r_c=sigmoid(logit_c)`.

```
lambda_c,t = 2 r_c,t / (1 + sum_c r_c,t)
D_t = lambda_anchor,t + sum_c lambda_c,t
belief_t = (lambda_anchor,t anchor_t + sum_c lambda_c,t v_c,t) / D_t
output_t = p_t + .25 tanh(gate) * (belief_t − clip(p_t,−2,2))
```

The gate has two parameters initialized to exactly zero, giving bitwise unchanged finite raw base outputs. There is no random additive branch before fitting. The base is frozen in the first pilot. The signed gate can interpolate or extrapolate modestly; its absolute coefficient is <.25. The maximum branch correction is <1 for bounded belief/clip(p), irrespective of raw base tails. **This conservative cap can underpower the hypothesis.** Record gate coefficient and saturation; a failed capped pilot is not a capacity ceiling. Do not tune the cap against B to rescue a failed result.

`D_t` is always between .25 and 3. Evidence is **replaced, not multiplied/accumulated as independent per-row likelihoods**. Repeating observations cannot make effective precision diverge with plateau length. Correlations between channels are not proved absent and are not fully corrected by the cap. These are learned bounded information weights, **not calibrated posterior variances**; the model is a discriminative belief-inspired filter, not an exact Bayesian posterior.

Likewise the official weighted-Pearson optimum need not equal an ordinary unweighted posterior mean. The end-to-end target-wise weighted objective determines the useful estimate; no Gaussian likelihood or uncertainty-calibration guarantee is assumed.

### Parallel training implementation

All neural proposals depend only on observed context, not previous belief. They therefore batch across sequence time. Prefix EMAs use a diagonal affine scan; age uses prefix maximum. Last-update prefix indices plus gather produce carried slot values and anchor precisions. Write `belief_t=A_t anchor_t+B_t`, where `A_t=lambda_anchor,t/D_t` and `B_t=sum(lambda_c v_c)/D_t`. At an event:

```
anchor_t = c A_(t−1) anchor_(t−1) + c B_(t−1) + (1−c)u_t.
```

Quiet rows are identity transitions. This diagonal affine recurrence uses log(T) doubling without unstable cumulative-product division. First-row carry uses the supplied previous belief directly. `forward(...,parallel=True)` is the fitting path; `parallel=False` is the simple row reference. Numerical tolerances, rather than bitwise equality, are appropriate across different floating-point association orders. Gradient tests compare both paths in float64; inference parity tests use active nonzero gates in float32.

### Clean control

`transition_clock='row'` changes **only** prior transition frequency. Both arms use identical actual-price ages, prefix summaries, observation-refresh masks, survival updates, parameter count, initial weights, fitting rows, objective, and optimizer. A prior control bug that also refreshed all evidence on every row was caught by review and fixed with a failing-then-passing mask-parity regression. A rate-matched exogenous-trigger control remains a proposed follow-on, not implemented here: rates must be fixed from fitting prefixes; never choose rate from a completed evaluation sequence or future events.

## Costs and verification

Default incremental architecture: **6,088 trainable parameters; 24,352 fp32 parameter bytes; 1,792 normalization-buffer bytes; 556 bytes recurrent state; 6,048 dense MACs/row**, plus scalar activations, comparisons, reductions and temporary arrays. Recurrent state layout in the NumPy engine: previous raw 112; anchor mean 2; anchor precision 2; slot means 8; strengths 8; belief 2; regime EMAs 3; age 1; initialized flag 1 = 139 fp32 values. There are no sequence-length buffers at inference. The base hidden state is reused, not copied as additional recurrent memory.

A preliminary, non-exclusive synthetic adapter-only measurement recorded median **4.58 µs/row** (`benchmark.json`, active gate, Numba, one numerical thread, container x86_64, not EPYC). This is not a scorer feasibility certification. The later exclusive complete-wrapper benchmark (`../benchmark_receipt_20261031/summary.json`, independently recomputed in `../critic_benchmark_check.json`) found a worst paired active-filter/base ratio of **1.2771×** across nine regime/repeat comparisons. Applying that ratio to the reported historical champion runtime gives **32.00 minutes**, or **35.21 minutes with 10% stress applied to the whole estimate**. This is an explicitly foreign-CPU estimate, not an observed EPYC scorer pass. It supersedes adapter-only timing as the useful feasibility evidence; it is not an additive estimate from unrelated microbenchmarks. Model weights are far below 20 MB, but actual packed submission size and complete runtime still require validation. Include callback overhead, all warm-up rows, dense-event worst case, reset cost and JIT startup in the final shipping check.

`green_tests.log` records **20 passed in 3.31 seconds**, including the corrected P3-only loader fixture and learned-gate metadata check. `p3_red.log` shows the old integration failing before `--p-name` was made explicit (default P3); the selected filename and path are now recorded, not inferred from prose. The inference code was unaffected. Independent frozen-source long-stream receipts in `../critic_verified/critic_long_stream.json` report 20,000-row filter Torch/Numba maximum error 2.24e−8 and parallel/reference-chunk maximum error 4.10e−8. Local contract tests cover: exact zero-gate preservation including raw predictions outside ±2; future-mutation/prefix-regime causality; quiet i1 updates without changing the prior; survival updates for identical rows; bounded precision over 1,500 repeated rows; event refresh; state reset and sequence independence; full/chunk/single-step parity; nonzero NumPy/Numba parity; gradient flow across quiet rows/events; zero gate opening on the first optimizer step; explicit TBPTT detach; parallel/reference forward and gradient parity; clean row-control masks; actual SeqModel hooking and synthetic `Split`-loader fitting. Final integration status is backed by the test log; no real-data quality claim follows from it.

**Constructed failure:** `failure_demo.py` gives a valid plateau-constant synthetic target and a perfect base predictor, then makes the branch misinterpret unrelated i1 input. Official-form mean weighted correlation falls from 1.0 to 0.984895 (`failure_demo.json`). Structural target constancy and a precision cap do not ensure useful observations. Zero initialization protects only the initial model, not the fitted model.

Additional failure modes: real targets violate the presumed event support; event precision is miscalibrated; useful long histories are overwritten by four slots; the bounded mean cannot capture the desired teacher scale; shared context makes slots redundant/correlated; existing GRU already suffices; shifted fitting weights overfit target details; branch training under alpha1 only reproduces ENS6's information; overly conservative residual cap masks potential benefit. None is ruled out by synthetic tests.

## Next experiment and fixed gates

1. **Entry:** resolve parent audit/cache provenance; freeze fitting IDs and known-chain exclusions, weights/cache identity, primary metric, seeds, row support, and budget before fitting. Do not call the heavily reused B cohort fresh or independently timed. No label-derived inference regime. Verify event-support invariant on the fitting cohort before relying on it.
2. **Throughput/gradient smoke:** run the bridge below for two updates on actual locally held data; report peak GPU memory, seconds per chunk, gate coefficient, finite gradients and exact initial baseline parity. The bridge records gate coefficients, fraction of the .25 cap, and >95% saturation; CUDA peak-memory instrumentation remains a caller check. Abort a full pilot if projected four-arm cost exceeds the frozen user budget or if any contract fails. A vectorized CPU test is not evidence of CUDA throughput.
3. **Factorial pilot:** the same fixed fit IDs/updates and initializations in 2×2 arms: `{price-prior-clock,row-prior-clock} × {alpha=1 teacher-only,alpha=.5 teacher/label mixture}`. Keep the frozen backbone output as an unchanged fifth reference. No equal-event loss averaging: retain every eligible row and original target-wise normalization with `|clip(y)|*(P3+.05)`, excluding loss on rows 0–98 while still updating state. Teachers may vary within a plateau; never force ENS6 forecasts constant there.
4. **Before opening B:** use a predeclared, chain-disjoint fitting-period screen, recognizing its existing research exposure. Require at least +.0005 proxy-weighted mean WP versus unchanged base and +.0005 versus the matched row-clock arm in one predeclared objective, finite behavior, neither target mean worse, all-row change at least −.0003, and teacher-unlinked mean at least zero where that guard can be validly established. Record (do not silently exclude) saturated gates. The objective cannot be selected after looking at B. If only hybrid improves both clocks equally, that is an objective effect, not an event-filter architecture result.
5. **Confirmation, only for an earned pilot:** three matched seeds; mean official masked-B improvement at least +.0015 versus the corresponding baseline; positive shared-chain lower interval; no mean per-target loss; train-proxy guard no worse than .0005 and all-row guard no worse than .0003. For an event-mechanism claim also require event-minus-row mean at least +.0005 with positive paired-chain lower bound and consistent sign across seeds. These are proposed fixed gates to freeze jointly with the parent's overall plan, not measured outcomes; the stricter consolidated critic protocol governs any conflict. Existing B exposure and ancestor selection remain caveats; chain bootstrap alone omits training-seed uncertainty.
6. **Deployment:** actual base+adapter checkpoint export, long-stream parity, finite extreme inputs, warm-up/no-prediction updates, complete one-core EPYC stress timing and <20 MB packed artifact. Preserve champion unless all guards pass. No upload is authorized or executed by this prototype.

A small fitting pilot can precede confirmation; do not substitute its subtask/loss improvement for competition WP. Stop the fixed recipe if it fails. No B-driven coefficient, cap, slot-count, trigger-frequency or objective rescue sweep.

## Local commands (no competition data is requested here)

From this folder, with the provided CPU venv:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  ../../venv/bin/python -m pytest -q
```

On the user's machine, after provenance/fit-manifest approval, use the repository's own loader and checkpoint. `FIT_IDS.npy` contains positional **training** indices, not seq_ix labels, with all required known-chain exclusions already applied. The bridge never evaluates B and rejects an existing output directory:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/python /path/to/latent_filter/integration.py \
  --repo /path/to/private/repo --checkpoint /path/to/frozen/last.pt \
  --data-root /path/to/private/repo/data --fit-ids /path/to/FIT_IDS.npy \
  --teacher AUDITED_TEACHER_NAME --p-name P3 --clock price --alpha .5 \
  --device cuda --batch 8 --chunk 1000 --epochs 1 --max-updates 2 \
  --out /new/path/latent_price_hybrid_smoke
```

This is a **fitting bridge, not a completed experiment runner**: chain isolation and teacher provenance are caller prerequisites; outer evaluation/bootstrapping and end-to-end submission export are not implemented here. After the smoke and a frozen budget, full fitting uses `--max-updates 0 --epochs 6` and an explicitly agreed batch size, repeated for the factorial arms. Keep update counts and row populations matched. The selected teacher filename must have the already-audited clipping contract. The normalization buffers are frozen checkpoint statistics, never recomputed from a full evaluation sequence.

## Literature boundary

- [Becker et al., Recurrent Kalman Networks, ICML 2019](https://proceedings.mlr.press/v97/becker19a.html) demonstrates learned factorized filtering with scalar updates and end-to-end backpropagation. It motivates computational feasibility, not this anonymized target's observation model or a market-score improvement. This adapter is not an RKN reproduction.
- [Bissiri, Holmes and Walker, generalized Bayesian updating](https://arxiv.org/abs/1306.6430) distinguishes loss-based belief updates from a fully specified likelihood. It does not license treating correlated rows as independent or interpreting this adapter's bounded scores as calibrated uncertainty. Its coherence results are not claimed for this heuristic slot replacement.

Only these primary literature sources were consulted for the filtering mechanism; no current competition-participant solution or external market dataset was used.

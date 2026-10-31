# Architecture pilot v2: authoritative pre-data protocol

**Status:** implemented and tested with synthetic data only. No competition training, GPU timing, score improvement, or EPYC qualification has been measured. This file is the single decision-rule authority for the architecture, microstructure, and Critic reports. Freeze its hash and the source hashes before running the real-data block. Any later change defines a new experiment.

## 1. What is being tested

The funded first block uses fixed **0.5 × clipped ENS6 prediction + 0.5 × clipped label** targets. There are three matched warm-start continuations from the same train-only GRU128 checkpoint within each seed:

| Arm | Added branch | Write coefficient | Erase coefficient |
|---|---|---|---|
| BASE | none; extra optimization control | — | — |
| UNSIGNED | four 16×16 matrix memories | sigmoid(z) | sigmoid(z) |
| SIGNED | identical parameters/state/readout | sigmoid(z) | 1.8 sigmoid((9/13)z + ln(5/13)) |

SIGNED permits a negative **along-key carry coefficient**; its erasure remains positive. Both erasure maps start at 0.5 with derivative 0.25. Their curves differ elsewhere, including below one. Keeping write common removes the write-amplitude confound but does not isolate the negative-eigenvalue effect by itself.

For each head and each row, use normalized current/past-only raw+difference features to form normalized q,k and bounded v=tanh(Vu). The exact update is `S′=αS; S=S′+k(write*v−erase*kᵀS′)ᵀ; output=qᵀS`. The feature branch observes all224 inputs directly. Its linear64→2 head starts exactly zero, so the initial overall predictions equal the incumbent. Both base and branch then train jointly. The common log-decay is `−softplus(a)−1e−4`. Biases compensate that floor to initialize time constants16/64/256/1024 rows. No RMS normalization is applied to the branch output. Its correction is added to the base's linear two-target prediction; the competition metric subsequently clips both arms equally.

**Numerical contract:** FP32 projections, memory, and WY core; microchunk16 inside TBPTT1000; erase maximum1.8; minimum log-decay1e−4; L2 normalization epsilon1e−6. Checkpoint and CPU formats are version2 and store these fields explicitly. Earlier prototype checkpoints and missing contracts are rejected. No silent default migration is allowed. Bounds and microchunk length are numerical design choices made before data, not tuned on validation.

The original unbounded prototype failed a legal full-model alternating-input parity test (maximum output error7.37e−5 versus the2e−5 gate). V2 removes near-unit negative reflections. Its remaining hypothesis is short reversing corrections together with slow positive memory. This is narrower than a claim about long discrete state tracking. Mathematical contraction in exact arithmetic is not a universal FP32 parity guarantee; every trained candidate must pass full-wrapper replay on actual rows.

## 2. Exact matching and lineage

Train-only continuation: **six epochs, batch128, chunk1000, AdamW3e−4, betas(.9,.99), weight decay1e−4, cosine schedule with3% warmup, clip norm1, no AMP/TF32, no EMA, no dropout/augmentation**. The lower learning rate is a predeclared continuation recipe; the untouched incumbent remains a separate reference. Every arm resets optimizer state and uses the same row order, fitting cohort, target cache, clipped-label weight source, normalization buffers, schedule, and update count. Train row weight is `|clip(y)|*(P3+.05)`.

The400 canonical train holdout IDs and their known linked training neighbors are excluded from new continuation fitting. This does **not** erase exposure inherited through the initializer, teachers, P3, or past selection. The train/P3 result is a conditional historical robustness diagnostic unless the entire upstream exclusion history is independently proved. Export both P3 and P3+.05 metric variants; never compare their levels interchangeably.

Each final continuation receives the same local production analogue: **validation A only, four epochs, batch64, chunk1000, learning rate3e−4, warmup0.1, weight decay1e−4, label/ENS6 alpha0.5, true mask+.05**. Use the fixed final checkpoint, never the best B epoch. The original incumbent also receives this A-only fine-tune as a separate reference; it must not replace the matched BASE continuation in architecture comparisons. The logged public best used a different warmup in one seed, so this is not claimed to reproduce that exact submission recipe.

The driver hashes checkpoint, adjacent original `meta.json`, code and known-chain map; records full fitting IDs/order/update counts and cache headers/stat identities; and rejects known B/all-validation fitting or unknown direct initializer histories. Large cache identity is **not** an alignment/content proof. Run the main audit's alignment and teacher-cache checks before this pilot. Inherited teacher selection on B and repeated B reuse remain disclosed. “Unlinked B” means B sequences without a known chain shared with A, not universally independent ancestry. Each inference sequence resets both GRU and matrix memory; no inference state joins sequences.

## 3. Spending and decision gates

**Budget:**6 GPU-hours nominal for this architecture track;8 GPU-hours absolute conditional cap after cost/learning smoke and a positive one-seed spending gate. No automatic Mamba/xLSTM/RWKV/context sweep is funded. A standalone direct-label block (alpha0) is **disabled by default**. It may be enabled only from the initial hardware-profile forecast, before opening any architecture B results, when the entire extra three-arm continuation+FT+replay block and the confirmation reserve fit the8-hour cap. Record that enable/disable decision and forecast in the frozen preregistration. It cannot be enabled later as rescue for an unfavorable B result. No across-objective contrast is credited to architecture. Teacher-only alpha1 is supported as a compression diagnostic, not a funded discovery arm.

Before full training, run64 optimizer updates for BASE/UNSIGNED/SIGNED with the full planned schedule. Profiling checkpoints are always ineligible and never promoted, even if the update cap covers the configured schedule. Check finite loss/gradients, no OOM, peak allocated≤13.5GB and reserved≤14GB on the shared24GB device, and branch median update time≤2× matched BASE. Estimate all remaining training, fine-tuning, replay and export costs from that actual device, adding25% time reserve. Proceed only if the next stage fits the remaining cap and coexisting jobs retain their required memory. If batch128 does not fit, re-register an equally matched protocol; silently reducing only a branch's batch or update count is prohibited.

### Screen: one matched seed, after the identical A-only fine-tune

A memory arm earns confirmation spending if all of these hold:

- Mean-target true-mask B gain versus matched BASE≥0.0010.
- Mean-target true-mask A-unlinked-B gain versus matched BASE≥0.0005.
- Neither individual B target, B all-row mean, nor conditional train-P3/P3+.05 mean loses more than0.0005.
- Actual checkpoint full-wrapper causal/parity/size tests pass; measured projected scorer time including172s overhead≤55 minutes, preserving a five-minute margin to the60-minute hard limit.

**UNSIGNED may qualify independently.** If only UNSIGNED passes, confirm UNSIGNED versus BASE and describe any gain as a shared learned-memory benefit. If SIGNED passes but does not beat UNSIGNED on both B and A-unlinked B, do not claim expanded erasure superiority; choose UNSIGNED for confirmation if it passes its own gates. If only SIGNED passes its BASE/unlinked gates, it may earn confirmation as a nonspecific memory-branch benefit even without winning both SIGNED−UNSIGNED comparisons; retain all three arms and withhold signed-specific attribution. If both pass and SIGNED beats UNSIGNED on both guards, confirm all three arms to keep the mechanism comparison. If neither passes, stop this architecture block; a small negative result does not establish a causal ceiling.

### Confirmation: three matched seeds, fixed recipe and objective

Use the corresponding train-only base checkpoints for seeds0/1/2. Within each seed all compared arms use the identical initializer. Confirm a candidate only when:

- Mean of the **three per-seed score differences** versus BASE≥0.0015 after the same fine-tune.
- At least two of three differences are positive, and none is below−0.0005.
- A paired whole-chain95% bootstrap lower bound for the mean per-seed difference is positive, using common chain resamples across all arms and seeds.
- The A-unlinked-B mean difference is positive; target/all-row/conditional train guards above still pass.
- Trained CPU parity and calibrated EPYC/scorer time/size gates pass.

For a SIGNED-specific performance claim, also require mean SIGNED−UNSIGNED≥0.0005, positive paired-chain lower bound, and positive A-unlinked mean. For a **negative-carry mechanism** interpretation, require erasure>1 actually used after the head becomes nonzero and compare the same frozen signed checkpoint with its erasure capped at1. A cap-induced score loss supports dependence on that behavior but is not an unbiased estimate of an optimally retrained constrained model. Report gate usage, head norm, memory norms and saturation. A shared gain in both branches does not identify signed carry as its cause.

These are predeclared spending thresholds, not a claim of power to rule out smaller effects. Bootstrap intervals condition on fitted models and observed chains; they do not include period shift, hidden links, upstream leakage, or historical search. Do not average seed predictions and substitute that ensemble score for the mean single-model recipe comparison. Public scores are reserved for a final qualifying candidate and one replicate/robustness check, not architecture sweeps.

## 4. Runnable commands

Use the audited repository checkout with its own environment. Put this delivered `probes` directory on `PYTHONPATH` together with the repo; `architecture` and `audit_probes` must both be importable. The checkpoint's original adjacent `meta.json` must remain present.

```bash
cd /path/to/wnn-connectome
export AUDIT_PROBES=/path/to/audit_delivery/probes
export PYTHONPATH="$PWD:$AUDIT_PROBES"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
ARCH_PY=.venv/bin/python
ARCH_BASE=runs/gru128_ens6_e6/last.pt
ARCH_CHAINS=runs/probes/chain_ids_m2.npy
"$ARCH_PY" -m architecture.preflight \
  --base 0=runs/gru128_ens6_e6/last.pt \
  --base 1=runs/gru128_ens6_e6_s1/last.pt \
  --base 2=runs/gru128_ens6_e6_s2/last.pt \
  --out runs/arch_v2_base_preflight.json
```

Test the delivered implementation before touching data:

```bash
"$ARCH_PY" -m pytest -q "$AUDIT_PROBES/architecture/test_architecture.py"
```

Cost/learning smoke (no candidate scores; no reuse of these checkpoints):

```bash
for ARCH_ARM in base unsigned signed; do
  "$ARCH_PY" -m architecture.train_pilot \
    --init "$ARCH_BASE" --out "runs/arch_v2_profile_${ARCH_ARM}_s0" \
    --arm "$ARCH_ARM" --objective mixed --seed 0 --chains "$ARCH_CHAINS" \
    --epochs 6 --batch 128 --chunk 1000 --lr .0003 --warmup-frac .03 \
    --max-updates 64 --no-final-eval --cuda-memory-fraction .58
done
```

Inspect each `training_summary.json`: `complete=false`, `candidate_eligible=false`, finite losses, common `cohort`/`order_sha256`/schedule, timing and GPU memory. The projection is explicitly compute-only; include actual I/O/evaluation elapsed time and25% reserve in the budget decision.

Untouched incumbent reference and its A-only production analogue:

```bash
"$ARCH_PY" -m architecture.evaluation --ckpt "$ARCH_BASE" \
  --out runs/arch_v2_incumbent_eval_s0 --chains "$ARCH_CHAINS"
"$ARCH_PY" -m architecture.train_pilot --init "$ARCH_BASE" \
  --out runs/arch_v2_incumbent_ftA_s0 --arm base --objective mixed \
  --training-split valid-a --epochs 4 --batch 64 --chunk 1000 \
  --lr .0003 --warmup-frac .1 --seed 0 --chains "$ARCH_CHAINS"
```

Funded one-seed block, only after the cost gate:

```bash
for ARCH_ARM in base unsigned signed; do
  "$ARCH_PY" -m architecture.train_pilot \
    --init "$ARCH_BASE" --out "runs/arch_v2_mixed_${ARCH_ARM}_s0" \
    --arm "$ARCH_ARM" --objective mixed --epochs 6 --batch 128 --chunk 1000 \
    --lr .0003 --warmup-frac .03 --seed 0 --chains "$ARCH_CHAINS"
  "$ARCH_PY" -m architecture.train_pilot \
    --init "runs/arch_v2_mixed_${ARCH_ARM}_s0/last.pt" \
    --out "runs/arch_v2_mixed_${ARCH_ARM}_ftA_s0" \
    --arm "$ARCH_ARM" --objective mixed --training-split valid-a \
    --epochs 4 --batch 64 --chunk 1000 --lr .0003 --warmup-frac .1 \
    --seed 0 --chains "$ARCH_CHAINS"
done
"$ARCH_PY" -m architecture.compare \
  --base runs/arch_v2_mixed_base_ftA_s0/evaluation \
  --unsigned runs/arch_v2_mixed_unsigned_ftA_s0/evaluation \
  --signed runs/arch_v2_mixed_signed_ftA_s0/evaluation \
  --out runs/arch_v2_mixed_screen_s0.json
```

The comparison rejects mismatched objective, cohort, source hashes, order, updates, initializer, fine-tune flags and missing chains. Outputs are per-target/per-seed deltas and conditional paired-chain intervals. A `performance_spend_gate=true` alone does not include the runtime, mechanism, or provenance qualifications.

Trained streaming/export check on actual supplied rows (Torch-free submitted wrapper):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$ARCH_PY" -m architecture.feasibility \
  --checkpoint runs/arch_v2_mixed_signed_ftA_s0/last.pt \
  --split valid --indices 0 1 --repeats 7 --out runs/arch_v2_signed_runtime_s0
"$ARCH_PY" -m architecture.evaluation \
  --ckpt runs/arch_v2_mixed_signed_ftA_s0/last.pt --erase-cap 1 \
  --out runs/arch_v2_signed_cap1_eval_s0 --chains "$ARCH_CHAINS"
```

Expected runtime receipt: source checkpoint/hash and actual sequence IDs, finite full20k outputs, maximum absolute error<2e−5, target metric parity error<1e−7, archive bytes≤20,000,000, cold-init time, seven paired host ratios. This host timing is not a scorer guarantee. Use the actual EPYC/scorer calibration to check `cold_init + 39,400,000*us_per_row/1e6 + 172 ≤ 3300 seconds`; confirm on a representative workload before using a submission slot.

Seed1/2 names are documented in `RESEARCH_20261029_LABEL_HALF.md:36`; the files were not supplied here. The preflight above requires their actual checkpoints, original metadata, correct seed/ENS6 recipe and equivalent ModelConfig. A missing backbone stops confirmation: do not silently substitute seed0 or relabel a continuation. Retraining missing backbones requires a separately qualified cost and provenance plan inside the same cap.

Exact confirmation block if SIGNED is selected, after the screen and budget gates:

```bash
for ARCH_SEED in 1 2; do
  ARCH_BASE="runs/gru128_ens6_e6_s${ARCH_SEED}/last.pt"
  test -f "$ARCH_BASE" && test -f "runs/gru128_ens6_e6_s${ARCH_SEED}/meta.json" || exit 1
  for ARCH_ARM in base unsigned signed; do
    "$ARCH_PY" -m architecture.train_pilot \
      --init "$ARCH_BASE" --out "runs/arch_v2_mixed_${ARCH_ARM}_s${ARCH_SEED}" \
      --arm "$ARCH_ARM" --objective mixed --epochs 6 --batch 128 --chunk 1000 \
      --lr .0003 --warmup-frac .03 --seed "$ARCH_SEED" --chains "$ARCH_CHAINS"
    "$ARCH_PY" -m architecture.train_pilot \
      --init "runs/arch_v2_mixed_${ARCH_ARM}_s${ARCH_SEED}/last.pt" \
      --out "runs/arch_v2_mixed_${ARCH_ARM}_ftA_s${ARCH_SEED}" \
      --arm "$ARCH_ARM" --objective mixed --training-split valid-a \
      --epochs 4 --batch 64 --chunk 1000 --lr .0003 --warmup-frac .1 \
      --seed "$ARCH_SEED" --chains "$ARCH_CHAINS"
  done
done
"$ARCH_PY" -m architecture.compare \
  --base runs/arch_v2_mixed_base_ftA_s0/evaluation \
  --base runs/arch_v2_mixed_base_ftA_s1/evaluation \
  --base runs/arch_v2_mixed_base_ftA_s2/evaluation \
  --unsigned runs/arch_v2_mixed_unsigned_ftA_s0/evaluation \
  --unsigned runs/arch_v2_mixed_unsigned_ftA_s1/evaluation \
  --unsigned runs/arch_v2_mixed_unsigned_ftA_s2/evaluation \
  --signed runs/arch_v2_mixed_signed_ftA_s0/evaluation \
  --signed runs/arch_v2_mixed_signed_ftA_s1/evaluation \
  --signed runs/arch_v2_mixed_signed_ftA_s2/evaluation \
  --out runs/arch_v2_mixed_confirmation.json
```

If only UNSIGNED was selected, use `for ARCH_ARM in base unsigned` in the confirmation block and omit all three `--signed` arguments. The same CLI then evaluates the two-arm comparison. No ensemble-prediction shortcut is allowed.

## 5. What this can and cannot establish

Passing all gates supports a useful **conditional recipe improvement** and deployable cost, subject to public/private transfer. It does not prove new information, a0.80 route, a causal maximum, or absence of inherited leakage. Failure closes this compact warm-start recipe and objective/budget, not all state-space models or all possible causal memory. The causal score remains empirically unidentified without stronger experiments on real supplied data.

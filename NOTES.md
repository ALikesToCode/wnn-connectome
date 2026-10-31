# Experiment notes

Local scores are Global Weighted Pearson on the validation mask (`valid`), and on valid half B
(`B`, the sequences no mask model has seen). Our metric reproduces the organizers' baseline
score (0.617052) exactly.

## Public leaderboard

| Date (UTC) | Submission | Valid | B | Public LB | Scoring time |
|---|---|---|---|---|---|
| 2026-10-25 | gru128_diff | 0.67936 | 0.67198 | 0.64861 | 25m46s |
| 2026-10-25 | baseline_submission (organizers) | 0.61705 | | 0.59353 | 25m41s |
| 2026-10-25 | zero (timing probe) | | | 0.00000 | 2m52s |
| 2026-10-25 | gru128_rw1 | 0.68083 | 0.67330 | 0.65376 | 25m52s |
| 2026-10-25 | ens gru128_rw1 + lstm128 (0.5/0.5) | 0.68376 | | 0.65578 | 50m26s |
| 2026-10-26 | gru128_rw2 (gamma 2) | 0.68070 | 0.67374 | 0.65268 | 25m41s |
| 2026-10-26 | lstm128_kd10 (student of T5) | 0.68510 | 0.67791 | 0.65578 | 34m57s |
| 2026-10-26 | ens_gruP3_lstmPf (pair, train only) | 0.68503 | 0.67814 | TIMEOUT | 61m57s |
| 2026-10-26 | ens_fin_rw1 (pair, train + valid) | | | TIMEOUT | 61m57s |
| 2026-10-26 | lstm128_kd12fin (student of T12, train + valid) | | 0.67841* | 0.65659 | 34m22s |
| 2026-10-27 | lstm128_kd12 (student of T12, train only) | 0.68526 | 0.67771 | 0.65671 | 35m32s |
| 2026-10-27 | lstm128_kd12_ftall (lstm128_kd12 fine-tuned on all valid) | 0.69677* | 0.69029* | 0.66004 | 35m32s |
| 2026-10-27 | gru128_kd12fin_y_ft (train T12 + all valid labels, then valid fine-tune) | 0.71178* | 0.70603* | 0.65858 | 24m22s |
| 2026-10-27 | gru128_kd12fin_y_s1_ft (seed replicate of the row above) | | | 0.65972 | 24m11s |
| 2026-10-27 | lstm128_kd12fin_y_ft (LSTM version of gru128_kd12fin_y_ft) | | | 0.65826 | 33m51s |
| 2026-10-28 | lstm128_kd12_ftall_ro (lstm128_kd12_ftall + all-valid readout) | | (A analog 0.68064) | 0.65999 | 37m51s |
| 2026-10-28 | lstm128_kd12_ftall_e8_ro (8-epoch all-valid fine-tune + readout) | | (A analog 0.68076) | 0.66001 | 37m36s |
| 2026-10-28 | gru128_ens6e6 (GRU128 student of the ENS6 causal ensemble, train only) | 0.68938 | 0.68236 | 0.66162 | 24m31s |
| 2026-10-28 | gru128_ens6_ftall (gru128_ens6e6 fine-tuned on all valid, ENS6 alpha 0.5, no head) | | (A analog 0.68376) | 0.66404 | 24m51s |
| 2026-10-28 | gru128_ens6_ftall_s1 (seed 1 of the row above, base and fine-tune) | | (in-sample 0.69451) | 0.66403 | 25m16s |
| 2026-10-29 | gru128_ens6_ftall_s2 (seed 2 base and fine-tune, warmup 0.03) | | (in-sample 0.69458) | **0.66442** | 25m41s |
| 2026-10-29 | gru128_ens6_trlab_ftall (train-label stage, then all-valid fine-tune) | | (in-sample 0.69629) | 0.66405 | 25m41s |
| 2026-10-29 | gru128_la16e6_ftall (LA16 student, all-valid fine-tune, no readout) | | (A analog 0.68262) | 0.66382 | 24m32s |

Takeaways:
- Row weighting by P(is_scored) moved the leaderboard 3.5x more than validation
  (+0.0052 vs +0.0015). The ensemble moved it about 0.7x its validation gain.
- Platform harness overhead is ~2m52s; GRU128 compute ~23 min; LSTM128 ~24.6 min.
  A GRU128 + LSTM128 pair fits the 60 min limit with ~9 min to spare.
- gamma 2 vs gamma 1 on the leaderboard: -0.0011, the same direction and size as on B. The 3.5x
  transfer of the original row weighting does not extend to tuning gamma.
- The distilled LSTM128 alone equals yesterday's two-model ensemble on the leaderboard (0.65578).
- Our submissions ran concurrently on the scorer and slowed each other down. Both GRU128+LSTM128 pairs
  (50m26s when run alone on 2026-10-25) TIMED OUT at 61m57s while running alongside each other and
  a single. The former ~40-minute policy addressed that contention. October 30: use the actual
  60-minute allocation for accuracy-qualified candidates with measured margin, running alone.
  Require a conservative estimate <=55 minutes and a 10% stress estimate <60 minutes; see
  RESEARCH_20261030_CPU_BUDGET.md. Never overlap such a probe with another submission.
- The LSTM single took 34m57s on the scorer (local 28 us/row) while the GRU single took 25m41s
  (local 23 us/row). Pairs may approach the 60 min limit; prefer single students.

## Validation results worth remembering

- Mask model P3 (hidden 192, 10 epochs, AUC 0.947 on B) vs P (hidden 128, 6 epochs, AUC 0.941):
  +0.0018 on B for the GRU (gru128_rw1P3 0.67511) but -0.0003 for the LSTM (0.67506 vs 0.67540).
  P4 (hidden 256, 3 layers) only reaches AUC 0.9486.
- Row-weight exponent: gamma=1 beats gamma=2 on B with P3 (GRU 0.67511 vs 0.67388; LSTM 0.67506
  vs 0.67281). gamma=2 with P was +0.0004 for the GRU (noise).
- Adding valid half A to training with the TRUE mask as row weights (gru128_vAtm): B 0.67591
  (0.67608 at epoch 2) vs 0.67511 without. Adding it unweighted (gru128_vA3) did not help.
- Per-sequence mask rate ranges 1%-39%; the mask follows a2/a3 and i0 trade activity.
- Predictions are calibrated across target-scale bins (best per-bin multiplier 0.90-1.0).
- lstm128_rw1: valid 0.68303, B 0.67540 (best single so far).
- Dropout and weight decay do not help; adding valid half A to training did not help B.
- 5-model average (gru128_rw1, gru128_rw2, lstm128_rw1, lstm128, gru128_s1): valid 0.68525.
- Targets are not a linear function of future price-like feature changes (r ~0.3-0.39),
  so there is no lagged-target shortcut.
- Targets change ONLY on rows where the i0 price-like columns (0-21) change: P(target change | no
  i0 price change) = 0.0000, P(i0 price change | target change) = 1.000. i0 prices change on ~29% of
  rows, and the target then changes with probability ~0.35. So each target is constant between i0
  price events. A linear fit on the next K events' price-column changes still gives only r ~0.3.
- i0 price columns move together (|corr of changes| up to 0.99, some sign-flipped), take ~10 distinct
  values per sequence, and do not trend: a tick-grid ladder relative to a moving reference.
- No position effect: WP at steps 99-500 (0.70) is as good as later, so long context is not needed.
- About 19% of target variance on scored rows is between sequences; the model gets those levels
  right (r 0.87-0.89) but reaches only r 0.63 within sequences.
- Predictions do not lag targets: corr(y_t, p_t+L) peaks at L=0.
- Tested capacity increase did not help: lstm256_do1 (hidden 256, dropout 0.1, lr 1e-3) B 0.67572 vs
  0.67506-0.67540 for LSTM128. This does not rule out other representations or architectures.
- No gain from: auxiliary heads predicting targets at other offsets (B 0.67512 / 0.67542),
  gamma 0.5 (0.67356), slow-EMA input features (worse), valid half A repeated twice (0.67585).
- Half-B pairs (0.5/0.5): gru128_vAtm + lstm128_rw1Pf 0.67862, gru128_rw1P3 + lstm128_rw1Pf 0.67814,
  gru128_rw1P3 + lstm128_rw1 0.67781.

- Bagged teachers saturate: 6 models on 80% bags average to B 0.67777, and adding them to T12 (18
  members) gives B 0.67874 vs 0.67884. More members of the same family add nothing.
- Dropping raw columns: without a0-a7 (gru128_noA) B 0.67417 (-0.0009 vs gru128_rw1P3, noise level);
  without i1 (gru128_noI1) B 0.6636 at epoch 2 (-0.011). i1 carries real lead information.
- Holding predictions constant between i0 price events destroys the score (lstm128_kd12 B 0.67771 ->
  0.58922; span mean 0.64094, EMA 0.3 within spans 0.67411). Information arriving between i0 events
  (mostly i1) moves the forecast, even though the target itself only changes on i0 events.
- Longer training overfits the training sequences themselves: gru128_e10 (no row weights) peaked at
  epoch 4 (B 0.66936) and fell to 0.65930 by epoch 7 while train loss kept falling and the train-holdout
  score fell too (0.4509 -> 0.4308).
- Fine-tuning a train-only model on valid half A (true-mask weights, batch 64, 3 epochs) lifts B:
  gru128_rw1P3 0.67511 -> 0.67728 at lr 3e-4 (0.67692 after one epoch), 0.67700 at lr 1e-4. Larger than
  adding half A to the training mix (+0.0008). Halves A and B come from the same period as each other;
  transfer to another period must be measured separately, rather than assuming this gain will persist.

- Fine-tuning the distilled student lstm128_kd12 (B 0.67771) on valid half A, target 0.5 teacher + 0.5
  true label: B 0.67909 after 3 epochs at lr 3e-4, 0.67938 after 6 (peak 0.67966 at epoch 4), 0.67928 at
  lr 1e-3; true labels only (alpha 0) 0.67882. lr 1e-3 is too high for the raw GRU (0.67599 vs 0.67728).
- Training a GRU student on train (teacher targets) plus valid half A with TRUE labels in one run
  (gru128_kd12_vAy): B 0.67890 vs 0.67796 for gru128_kd12. kd12fin used teacher targets on valid
  (alpha 1 everywhere), so it never learned from valid labels.
- Weight EMA (0.999) on students: no gain at the final epoch (lstm128_kd12_ema 0.67771 = kd12); it only
  helps mid-schedule, because the cosine schedule already anneals the weights.

- TCN teacher (scripts/tcn_teacher.py: gated dilated causal conv, kernel 3, dilations 1-512, receptive
  field 2047 rows, 1.36M params, 5 epochs on whole sequences, ~28 min): B 0.67436. Its predictions
  correlate 0.977 with gru128_rw1P3, the same as LSTM vs GRU (0.979); T12 + 0.1-0.2 TCN gives B 0.67897
  (+0.0001). These tested backbones have little useful prediction diversity; this is not evidence that
  architecture diversity in general is exhausted.
- GBDT teacher (Codex, scripts/gbdt_teacher.py, 365 causal features, predictions held between i0 events):
  B 0.58276; best blend with T12 +0.00002. Holding predictions between events alone costs ~0.09.
- Input stats recomputed on valid half A features (AdaBN-style) do not help: B 0.67367 (mean and std),
  0.67499 (mean only), 0.67532 (half-way mean) vs 0.67511.
- Oracle: replacing each sequence's weighted prediction level with the true weighted target level lifts
  lstm128_kd12 from B 0.67771 to 0.71355; matching within-sequence scale does nothing (0.66146). Sequence
  levels hold a large share of the remaining error.
- Epoch count controls train-period specialization: gru128_e6 peaks at epoch 3 (B 0.67217) and falls to
  0.66658 by epoch 5 while the train-holdout score stays at ~0.45; lr 1e-3 for 6 epochs peaks at 0.67275.
  No gain from 2000-row chunks (0.67512), per-sequence affine input jitter (0.67490).

- Where the fine-tune gain lives (lstm128_kd12 on valid half A, alpha 0.5): head only B 0.67841, input layer
  + head with the RNN frozen 0.67895, everything 0.67909 (3 epochs). Mostly a recalibration of the input
  mapping and the output. Longer at lr 2e-4: 0.6794-0.6796 over 4-7 epochs.
- Stacking: GRU student trained with valid-A labels (gru128_kd12_vAy, 0.67890), then fine-tuned on valid A:
  B 0.67983, the best clean half-B score so far. Mixing train data into the fine-tune (train + 2x valid A,
  1 epoch) loses the gain (0.67524 vs 0.67511 for the base).
- 3 epochs instead of 4 (gru128_e3): B 0.67543 vs 0.67511, with a lower train-holdout score (0.4491 vs
  0.4513). Less train-period fit, same transfer.

- Advisor ideas tested (Codex gpt-6-astra review, 2026-10-26): zero row-weight floor with the true mask during
  fine-tuning (unscored rows otherwise hold ~1/3 of the weight mass): GRU 0.67951 vs 0.67941, LSTM 0.67919
  vs 0.67909 (noise). WiSE-FT style interpolation of fine-tuned and base weights: 50% 0.67896, 75% 0.67925,
  100% 0.67941; no gain on B (which shares a period with A, so robustness to a new period is untested).
- gru128_e5: peak 0.67481 at epoch 4 of 5, then 0.67337. 3-4 epochs is the right length.

- Advisor review (Claude Fable 5.1, 2026-10-26), its CPU reads: the period shift is mostly event density
  (i0 price-change rate 0.19 train vs 0.29 valid; i1 volume-change rate 0.44 vs 0.58); scored rows come in
  short bursts tied to i1 price and i0 trade-volume changes; T12's sequence levels correlate 0.88-0.92 with
  the truth but their sd is 12% too small, and per-sequence feature statistics do not explain the residual.
- Prefix-statistics calibrator (fit y on p + expanding feature means on A, score B): 0.67765 with p only,
  0.67423 with all 146 features. Level de-shrinkage p + c * EMA_slow(p): worse for every c > 0 (T12 B 0.67884
  -> 0.67844 at c 0.1). These particular causal summaries did not recover the sequence-level headroom.
- Fine-tune in the reverse direction (lstm128_kd12 on valid B, scored on A): A 0.69283 -> 0.69436 (+0.0015),
  matching A -> B. GRU fine-tune seed repeat: 0.67901 vs 0.67941 (seed noise ~0.0004 for fine-tunes).

- Lookahead mask models (causal RNN fed inputs shifted 16 / 64 rows ahead) are worse, not better: AUC 0.9408 /
  0.9245 vs 0.947, and GRUs weighted by them B 0.67447 / 0.67375. The shift forces a delayed alignment.
- Event-density augmentation (drop a random share up to 40% / 20% of non-i0-event rows per train sequence):
  B 0.67514 / 0.67587 vs 0.67511. Below the +0.002 gate.

- Bidirectional mask model (scripts/mask_bidir.py, whole-sequence BiGRU, no EMA inputs, ~700 steps): AUC 0.868,
  under-trained vs the causal P3 (0.947); not a test of the idea. Parked: mask quality moved B by -0.0003 to
  +0.0018 before.

- Feature round 1 (2026-10-27, baseline protocol, B 0.67511): event features (per-group change flags, log age
  since the last change, change-rate EMAs) B 0.67458; deviation from the expanding per-sequence mean 0.67347.
  The GRU already recovers event timing and sequence level from the raw inputs.
- Throughput: until 6109681 a 4-epoch run took ~28 min, with the GPU idle ~80% of it. Numpy scoring ran
  ~5 min per epoch and each worker held 14 GB of pinned RAM, with the machine stalled on memory ~50% of the
  time. GPU scoring and recycled pinned buffers bring a run to ~8 min.
- Feature round 2 (B, baseline 0.67511): per-group cross-sectional mean/sd/min/max 0.67675 (+0.0016, best
  feature result so far), two-layer input MLP 0.67580, running price extremes 0.67579, event-anchored deltas
  0.67530, events + anchor + MLP 0.67526, log volatility EMAs 0.67409, event-clocked GRU on the first layer's
  outputs 0.67102. Train-vs-valid sequence reweighting (SW1, AUC 0.979): full weights collapse (0.57717),
  square-root weights peak at 0.67251 after 2 epochs then fall (0.66670). None passes the +0.002 gate.
- Conditional readout (Codex gpt-6-astra proposal, connectome/readout.py, scripts/readout_head.py): a ridge
  correction p + C . phi(p, g(x)) of a frozen model's output, where g holds 64 summaries of the current row
  (bid/ask volume shares, concentration and mean level; sign-aligned price shape) and phi includes p * g. The
  recurrent head is linear in its state and cannot form these products. Fit on half A residuals of
  lstm128_kd12, scored on all B rows: base 0.67771 -> 0.67958 (+0.00187, 95% sequence bootstrap
  [+0.00096, +0.00329]); the same head on the A-fine-tuned LSTM 0.67910 -> 0.68064 (+0.00154) and GRU
  0.67941 -> 0.68092 (+0.00151). It adds on top of valid fine-tuning. CPU engine and export support it
  (`connectome.export --readout`).
  GRU base gru128_kd12: 0.67796 -> 0.67985 (+0.00189); on the A-fine-tuned GRU +0.00161. Cost +1.6 us/row
  (LSTM, 21.5 -> 23.1 locally) and +1.1 us/row (GRU).
  It is period calibration, not missing capacity: fit on the 400 train-holdout sequences (P3 >= 0.5 as the
  scored-row proxy) it scores B -0.00027 [-0.00139, +0.00037]. Training it jointly during the valid
  fine-tune (from the ridge fit, lr 3e-4) is worse than fitting it after: LSTM B 0.68026 and GRU 0.68059
  vs 0.68064 / 0.68101 post hoc; a frozen ridge head with the backbone adapting around it, 0.68019.
- Baseline seed replicate gru128_rw1P3_s1: 0.67582 (vs 0.67511): seed noise ~0.0007 at the base stage.
  Further runs: all engineered features 0.67527, MLP head with 128 hidden units (hh) 0.67467, held noise 0.67439, group drop
  0.67513. Three fine-tune seeds from one base 0.67938 / 0.67993 / 0.67950; their average 0.67966.
- Fine-tune length on A (lr 2e-4), B without / with the head: 8 epochs 0.67943 / 0.68076, 12 epochs
  0.67904 / 0.68024, 16 epochs 0.67781 / 0.67898. The head adds +0.0012-0.0013 at every length.

## How far can this go (2026-10-27)

- Public vs local for the five train-only submissions: public ~ all-valid - 0.028, corr 0.90 (B 0.895).
  Valid subsets ranked by the period classifier (scripts/shift_proxy.py) do not track the public score
  better: 50% most train-like 0.972 but 25% / 10% most train-like 0.893 / 0.887, least train-like 0.78 and
  below. Five retrospectively selected points do not validate a new proxy. Under the rough observed
  offset, first place (0.674) would correspond to all-valid ~0.70 for a train-only model, but this is not
  a fixed mapping or a guarantee. The previous lstm128_kd12 was at 0.685.
- Tested ensemble: greedy weights over 27 train-only models reach all-valid 0.68623 (B 0.67875) vs 0.68526
  for the previous best single. Data scaling (GRU baseline protocol, equal steps): 2,500 sequences B 0.66187,
  5,000 0.67241, ~9,500 0.67511. An earlier estimate of ~+0.001 from adding valid's 1,873 sequences was an
  extrapolation, not a measured gain.
- Non-causal diagnostic: a dilated TCN that sees +-1023 rows (scripts/tcn_teacher.py --center) reaches valid
  0.990 / B 0.990. Future inputs contain very strong target information. Lookahead 16 rows (--lookahead 16):
  0.744 after one epoch. Neither this comparison nor the plateau of the tested causal models establishes a
  causal upper bound; the earlier claim that 0.8 is impossible for any causal model was unsupported.
- Delayed-label oracle (scripts/delayed_label_oracle.py, 400 B sequences, base 0.66914): correcting each
  prediction by the decayed mean residual of rows whose TRUE labels are H rows old gives +0.131 at H 16,
  +0.081 at H 64, +0.013 at H 256, negative at H 1024. With labels from the 16-row lookahead model (r 0.728
  with the truth), every tested setting loses (-0.0015 to -0.011). This rejects this reconstructor/correction
  grid, not every possible causal delayed-label proxy.
- Lookahead curve (TCN input shifted by L, 2 epochs, valid): L 16 0.748, L 64 0.836, L 256 0.937;
  the centered +-1023-row model reaches 0.990 after four epochs. More future context is strongly predictive.
- Lookahead-teacher distillation (learning with privileged information): a TCN that sees the next 16 rows
  (tcn_la16, valid 0.748) writes targets for train (`--write-teacher LA16`); a causal GRU student trained on
  them (baseline protocol, alpha 1.0) reaches valid 0.68717 / B 0.68024, vs 0.68217 / 0.67511 on labels and
  0.68541 / 0.67796 with the causal 12-model teacher T12. Alpha 0.5: 0.68622 / 0.67912. The teacher removes
  some target variation while retaining predictive structure; this is a working interpretation rather than
  an established mechanism. The student stays causal.
- Completed horizon sweep (train-only causal students, alpha 1, 4 epochs unless noted), all-valid / B:
  GRU LA8 0.68619 / 0.67917; LA16 0.68717 / 0.68024; LA32 0.68755 / 0.68080;
  LA64 0.68657 / 0.67930; LSTM LA16 0.68668 / 0.67976. Six-epoch GRU LA16 completed all six epochs:
  0.68797 / 0.68089 (not just the four epochs observed by the early completion checker).
  LA32's teacher scores 0.78595 / 0.78146; LA8's 0.72160 / 0.71541. Better teacher scores do not imply
  better students. The initial near-tie of LA32 (4 epochs) and LA16 (6 epochs) motivated the seed and
  calibration checks below. Best B improves +0.00578 over the direct-label GRU (0.67511), +0.00293 over
  the T12 GRU student (0.67796). B has been repeatedly used for experiment selection; it is held out from
  training, not a fresh private test. All calibration fits below keep B out.
- Ideas from the 2026-10-27 paper/competition survey, tested: label-free subspace alignment of the head
  input (SSA, scripts/ssa_probe.py) changes B by <= 0.0001; with a linear head a mean shift only offsets
  predictions, which global Pearson ignores. Shrinking predictions where 12 models disagree,
  p / (1 + a var): -0.0013 at a 0.1, worse beyond. Fine-tune loss mse + 0.3 x weighted Pearson: B
  0.67916 vs 0.67909.

### Lookahead students with calibration (2026-10-27)

- Fit on valid A only; evaluate B. GRU LA32: base 0.68080, readout alone 0.68306; four-epoch fine-tune
  with 0.5 LA32 teacher + 0.5 labels 0.68201, then the frozen base readout 0.68348. Using T12 instead
  during that same fine-tune gives 0.68140 / 0.68285. The privileged teacher helps beyond pretraining.
- Six-epoch GRU LA16: base 0.68089, readout alone 0.68308; four-epoch LA16/label fine-tune 0.68262,
  plus frozen base readout **0.68417**. Previous T12 GRU pipeline: 0.68101, so +0.00315. Fine-tune is
  lr 3e-4, batch 64, warm-up fraction 0.1, true mask plus row floor 0.05, alpha 0.5. Readout fits the
  train-only base's A residuals, not the fine-tuned model's in-sample residuals. Conditional bootstrap
  for adding the head after fine-tuning: +0.00155, 95% [+0.00032, +0.00358], without selection correction.
  Direct paired sequence bootstrap (2,000 resamples): new minus old train-only +0.00293, 95%
  [+0.00107, +0.00490]; full pipeline +0.00315, 95% [+0.00197, +0.00440]. Both targets improve.
  These are conditional intervals on the reused research holdout, not selection-adjusted significance.
  Moments/report: runs/heads/lookahead_pipeline_comparison.{npz,json}.
- LSTM LA16: base 0.67977, readout 0.68135; same four-epoch adaptation 0.68149, plus head 0.68234.
  Better than the old LSTM pipeline locally but below the new GRU. It is not selected for these slots.
- Independent LA32 seed (four epochs): all-valid 0.68701 / B 0.67988, versus seed 0's 0.68755 / 0.68080.
  Seed variation is still material; this supports the direction, not a precise ranking of nearby horizons.
  Matched six-epoch LA16 seed 1 also finished successfully: last all-valid 0.68778 / B 0.68104, versus
  seed 0's 0.68797 / 0.68089. Its best-all-valid checkpoint is epoch 4, B 0.68096; the cited 0.68104 is
  last, not that checkpoint. Keep the already selected seed-0 production pipeline; do not chase this tiny
  seed difference. Both six-epoch runs support the train-only improvement, but the full pipeline has one seed.
- Production GRU LA16 six-epoch base, fine-tuned on ALL valid for four epochs, and a separate all-valid
  base readout are ready. Scores 0.70270 before / 0.70461 after head are **in-sample**, not private-test
  evidence. Honest local evidence remains A -> B 0.68417. No future input is used by the exported GRU.
- Export checks on two full 20k-row sequences, float32 torch references: maximum errors 9.00e-6 (train-only),
  9.78e-6 (all-valid fine-tune), 9.06e-6 (fine-tune + head). All three PASS parity and unpacked smoke checks
  (warm-up, reset, deterministic finite float32, no torch). Zip sizes 856,263 / 856,247 / 862,555 bytes.
  CPU7, 20 sequences: 25.42 / 23.40 / 24.72 us/row under concurrent training. These local CPU projections
  are not scorer timings; budget roughly 27-33 minutes on the scorer, not the local 15-17-minute estimate.
- Full suite after the mixed-loss fix and new horizon/causality/distillation tests: **76 passed**, one
  read-only NumPy warning. Literature links, limits of negative results, and next discriminating tests
  are consolidated in [RESEARCH.md](RESEARCH.md).

### Representation/objective round (started 2026-10-27; RESULTS PENDING)

The user explicitly rejected stopping at 0.68417 B as insufficient. This round changes representations
and objectives, not just fine-tune length. Fixed six-epoch train-only student reference: LA16 seed 0
0.68089 B, seed 1 last 0.68104. Primary promotion gate is >=0.68289 on B (+0.002 over the fixed reference),
then valid-A adaptation/readout and CPU checks; the aspirational research target remains 0.70 B.
B is a reused model-selection holdout, not a fresh private test. Non-causal teacher scores do not pass
this gate on behalf of students. No pending experiment changes the October 28 submission plan yet.

Original nine-command round, using the same two resource-locked workers:
1. `gru192_la16_e6`: hidden/input width 192, same LA16 distillation, six epochs. A capacity test on the
   denoised targets, not a rerun of the old larger model trained directly on noisy labels.
2. `tcn_la16_s1e4`: independent seed-1 LA16 teacher, four epochs rather than the original two; then write
   LA16S1 targets. Training-only future context, never submitted. Seed and training length both change.
3. `gru128_la16_book_e6`: row-local depth-convolutional book encoder added before the recurrent stack.
   It jointly sees bid/ask price/size coordinates and their first differences at 11 levels of each
   instrument. Convolution is over book depth, not time; no future input. This is learned geometry,
   not an assertion that physical prices/volumes have been recovered from anonymized coordinates.
   Direct CPU export is deliberately blocked until a compatible runtime is implemented; alternatively
   distill a winning book model into the ordinary GRU. Do not accidentally submit it with a missing branch.
4-5. `gru128_la16_histlabel_e6` / `gru128_la16_histteacher_e6`: training-only 64-bin HL-Gauss auxiliary
   distributions, sigma 0.1, weight 0.3; one learns noisy labels, the other the configured distillation
   target. The main two-output regression head stays in place and deployment cost is unchanged.
6-7. `gru128_la16_wteacher_e6` / `gru128_la16_wuniform_e6`: keep P3 row weights and teacher targets fixed,
   but replace the MSE magnitude weights |true y| with |teacher| / 1. Tests the interaction between
   label-dependent metric weighting and privileged target fitting; no claim that either is theoretically
   superior for this metric. Existing label-weighted behavior is the default and remains unchanged.
8. `gru128_lamix_e6`: target blend 0.4 LA16 + 0.4 LA32 + 0.2 causal T12, fixed before seeing this result.
9. `gru128_la16ens_e6`: equal average of original LA16 and the independent longer-trained LA16S1 teacher.
   Waits for successful target generation; a failed producer must not silently become a missing-file run.

First completed command (1/9): `tcn_la16_s1e4` finishes all four epochs and target writing successfully,
all-valid 0.75199 / B 0.74618, versus original two-epoch LA16 teacher 0.74842 / 0.74267. LA16S1 files
are present with float16 shapes train (10607, 20000, 2), valid (1873, 20000, 2); endpoint sequence samples
are finite. Metadata confirms seed 1, lookahead 16, non-centered convolutions. This is a noncausal teacher
result, not a causal-student gain or submission candidate. The queued ensemble build validates all target
blocks before use; do not prebuild/overwrite those targets and cause its exclusive-write step to fail.

Second completed command (2/9): `gru192_la16_e6` finishes six epochs at all-valid 0.68900851 /
B 0.68171803. Relative to the fixed 128-wide six-epoch reference, gains are +0.00104 all-valid /
+0.00083 B. Positive, but below the preregistered B >=0.68289 promotion gate, so do not spend on its
calibration/export or replace the ready submission candidates. The higher-capacity result has no seed
replicate and no measured scorer runtime. Preserve the checkpoint for possible later teacher use;
prioritize the queued representation/objective trials instead. Best calibrated B remains 0.68417.

Commands 3/9 and 4/9 completed: `gru128_la16_histlabel_e6` reaches all-valid 0.68862071 / B 0.68194204
(+0.00105 B over the reference); `gru128_la16_book_e6` reaches 0.68857 / 0.68168 (+0.00079 B).
Neither point-output model meets the promotion gate. Do not implement the book CPU branch or export a
new production model on this evidence. Hist-label supervision has a modest positive result, not the
material gain sought here. Commands 5/9 and 6/9 also finish below the gate: histogram-teacher auxiliary
supervision 0.68764 / 0.68081 (all-valid / B); teacher-magnitude-weighted distillation 0.68090 / 0.67333.
The latter loses about 0.00756 B, so retain true-label magnitude weights rather than assuming teacher
weights are better. Original command 7 also finishes negatively: uniform-magnitude distillation reaches
0.68640 / 0.67911, about -0.00178 B versus the reference. Both magnitude-weight ablations fail to improve;
the direct-histogram trials below already retain the original label/P3 weighting. Original command 8,
`gru128_lamix_e6`, finishes at all-valid 0.68825 / B 0.68097: only +0.00008 B, so it is not promoted.
Original command 9, `gru128_la16ens_e6`, finishes at 0.68875081 / 0.68167302 (+0.00079 B); averaging the
independent LA16 teachers also fails the gate. Preserve the original six-epoch reference and ready archives.

Histogram-readout probe preregistered before B evaluation: expectation of 64 bin midpoints, with a
per-target convex blend selected using ONLY valid A from {0, .25, .5, .75, 1}. The probe streamed
per-sequence moments, not hidden-state caches. A chose histogram strengths [0.5, 0.75]. Completed B:
point 0.68194204, histogram alone 0.68168525, A-selected blend 0.68255154. Blend minus point +0.00060950,
paired 95% [-0.00059567, +0.00171063]. Its +0.00166 difference from the unadapted plain student includes
A-supervised blend selection, so it is not a like-for-like train-only improvement. The existing plain
student plus A-fitted ridge already scores 0.68308, above this blend. Do not integrate a new runtime or submit it. Source: scripts/hist_readout_probe.py;
report/moments: runs/heads/histlabel_readout_A.{json,npz}. The related 19 tests and full 118-test suite
passed (two existing warnings). This auxiliary-head result is not a test of pure distributional training.

Two additional direct-distributional trials, specified before starting either run, extend the monitored
batch from 9 to 11 commands: `gru128_hl64_la16_e6` and `gru128_hl64_label_e6`. Both use GRU128, six epochs,
64 bins, fixed sigma 0.1 (matching the auxiliary-head parameterization), P3 row weights and true-label magnitude weights. The former fits the LA16
teacher targets (alpha 1); the latter fits real labels as the target-source control. Loss is ONLY
weighted Gaussian-bin cross entropy, not teacher MSE plus an auxiliary CE. Train and evaluation
predictions are the distribution's expected bin midpoint; no untrained point head is scored. The
teacher-target run is compared with the fixed LA16 student; do not describe the label-target run as an
otherwise matched teacher ablation against a four-epoch label baseline. Same B promotion gate applies.
Implementation uses --loss histogram --hist-readout and explicitly blocks CPU export until a matching
runtime is implemented. Gradient, checkpoint, prefix/chunk causality, invalid-mode and export-guard tests
are in tests/test_histogram_model.py. A real-data smoke run of the pure teacher-target path passed;
35 related tests passed. Combined suite: **126 passed**, with two existing warnings. A subsequent
compatibility guard (9 probe tests passing) rejects direct histogram models in the auxiliary blending
probe, so a distributional forecast cannot be mislabeled as its old point head. The teacher-target
`gru128_hl64_la16_e6` has now finished at all-valid 0.68583921 / B 0.67862194, -0.00227 B versus the
matched ordinary-MSE reference. Do not implement its histogram CPU runtime or promote it. The real-label
control `gru128_hl64_label_e6` also finishes, at all-valid 0.68378 / B 0.67493. All eleven commands have
finished cleanly, with no new promoted causal model. No direct-histogram runtime is justified by either
result; the best validated calibrated pipeline remains B 0.68417.

Implementation: connectome/book.py, connectome/objectives.py, trainer flags, scripts/mix_teachers.py.
Mixing streams clipped float16 teacher files, validates shape/finiteness and never overwrites targets.
A real-data smoke run combining book encoding, histograms, uniform distillation weights and density
augmentation completed successfully (8 training sequences, not a performance experiment). Causality,
gradients, histogram tail mass, weighting/padding and histogram export parity have targeted tests.
First full combined suite: 95 passed; after adding book/MLP compatibility and its regression test,
final combined suite: **96 passed**, one read-only-array warning. All 7 book tests and the real-data
combined training smoke run pass. This verifies implementation paths, not candidate performance.

CPU-side nonlinear residual readout completed: **negative**. Frozen base B 0.68088838, existing A-fit
ridge 0.68307958, new trees 0.68091325. Tree minus base +0.00002486, paired 95% [-0.00005971, +0.00011494];
tree minus ridge -0.00216633, 95% [-0.00423631, -0.00094075]. Do not integrate or submit it.
The probe used 306 current-row features (prediction, causal hidden state, raw inputs, book summaries),
advanced the GRU on every row, and selected two shallow-tree configurations entirely within A (702 fit /
234 stopping sequences). Final all-A refit chose one tree per target, 80 total nodes, before scoring B
once. Thus it is a distinct negative result from the earlier event-held raw-feature GBDT, not a proof
against all nonlinear heads. Runtime 550.7 s, peak RSS 6.59 GiB, GPU reserved peak 146 MiB, four CPU threads.
Source/test commit 1e94595; artifacts in runs/tree_readout/grula16e6_A/, especially report.json and
B_sequence_moments.npz. The child reported a CPU-only suite of 100 passed / 3 CUDA-dependent skipped.
No backbone, CPU runtime, or submission plan changed. Completed task ID:
`node:delegated-task:command%3Amcp%3Ad581a189-35f0-42bd-8952-313ab09265e9%3Adelegate-task%3Aconnectome-tree-readout-r1`.

Teacher fit-versus-heldout diagnostic, before considering expensive cross-fitted teachers:
all 10,607 training sequences, with the same 10,207 fit / 400 holdout split (seed 0) excluded by all
three teachers. Rows after warmup use abs(clip(Y)) * (P3 + 0.05). This is a **train proxy-weighted**
correlation, not the official valid scored-mask metric; do not compare its level directly with valid WP.
Fit / heldout WP and fit-minus-heldout gap (500 independent sequence-bootstrap resamples):
- LA16: 0.713020 / 0.711834, gap +0.001186, 95% [-0.012951, +0.016975].
- LA16S1: 0.719873 / 0.716144, gap +0.003729, 95% [-0.010215, +0.019431].
- LA64: 0.841342 / 0.837859, gap +0.003483, 95% [-0.007696, +0.015561].
Held-minus-fit weighted MSE is -0.014781 / -0.007675 / +0.000358 respectively, also with every interval
including zero. Predictions are clipped for WP but raw for MSE against clipped Y. A NumPy calculation
of sequence 0 independently matches all seven cached moments for each teacher. Artifacts:
runs/probes/teacher_fit_gap.{json,npz}. No strong evidence here for large teacher memorization, but
400 heldout sequences leave wide intervals: this does not prove no overfitting or rule out useful OOF
gains. Do not automatically spend on two OOF teachers based on an unconfirmed explanation.

Moment-aware privileged distillation, **completed without promotion**:
keep real-label magnitude weighting as the reference; it is not inherently double counting.
An ordinary-density teacher learns Gaussian-bin CE with P3 row weights only, then emits four channels:
weighted conditional mean T0/T1 and expected absolute label A0/A1. For bin centers c and probabilities q,
A=sum(q*abs(c)) and T=sum(q*abs(c)*c)/A. A symmetric uncertain forecast can have T=0 while A is large;
therefore abs(T) is not an estimate of A in general, consistent with the failed teacher-magnitude control.

Under ideal nested context U=(student history X, teacher future information Z), W=abs(clip(Y)),
A=E[W|U], and any fixed teacher T(U), replacing W with A in the student's T-target MSE preserves the
expected gradient with unnormalized loss or a fixed/population denominator, and removes conditional
weight noise. Random minibatch normalization need not preserve that identity. If T=E[W*clip(Y)|U]/A,
the ideal student optimum is E[W*clip(Y)|X]/E[W|X], the metric-weighted conditional mean. A finite TCN
context need not contain all recurrent history; estimated density, midpoint discretization, Gaussian
smoothing, in-sample teacher fitting and finite minibatch normalization all limit this argument. No
promised gain.

Fixed comparison: one lookahead-16 density teacher, 64 bins, sigma 0.1, two epochs; two ordinary GRU128
six-epoch students, alpha 1, same teacher mean targets and P3 weighting. Control uses actual abs(Y),
treatment the paired expected-magnitude channels. No histogram student head or new inference branch.
Same B >=0.68289 gate before adaptation/export; B remains a reused research holdout.

Implementation commit a71f50a: connectome/moments.py, scripts/moment_teacher.py, trainer packet support,
and tests/test_moment_distillation.py. Full CPU suite: **185 passed, 3 CUDA-dependent skipped**, two
existing warnings. Parent GPU-available focused data/moment suite: **64 passed** (including pinned-buffer
coverage). Independent real-data GPU smoke passes a full batch16 teacher optimizer step, streaming
four-channel float16 prediction file, and two recurrent chunks under each student weight mode. Peak
allocated / reserved GPU memory: 4.328 / 5.340 GiB. These are implementation checks, not quality scores.
Source review confirms ordinary-density CE excludes abs(Y), whereas evaluation retains the real metric.
A regression test explicitly shows the finite-batch normalized-gradient caveat; defaults are unchanged.

Full producer completed successfully (task `bvzb2yfjy`, exit 0):
runs/moment_la16_h64s01_e2_v1/. Two-epoch all-valid teacher WP rises from 0.74514595 to 0.74954504;
the last checkpoint is best. These are **future-context teacher scores**, not causal-student gains or
evidence of meeting the B gate. MOMLA16_H64S01_V1 packets were published valid first, train last.
Full-file preflight checks every block: finite float16, valid (1873,20000,4), train (10607,20000,4),
mean targets within [-2,2], magnitude channels within [0,2]. No partial or malformed packet was accepted.

Magnitude diagnostic on the fixed 400 train holdout sequences, using P3+0.05 after warmup (not official
scored-mask WP): correlations of A with abs(clip(Y)) are 0.48078 / 0.48143. MSE is 0.31848 / 0.31752,
versus 0.41384 / 0.41275 for the constant mean fitted on the 10,207 fit sequences. Heldout mean A is
0.75308 / 0.75488 versus true mean magnitude 0.73850 / 0.73685: useful variation but imperfect calibration,
consistent with the smoothing/estimation caveats. This diagnostic is not a student performance result.
All-block report: runs/probes/moment_packet_v1.json.

Both six-epoch student commands completed with exit 0, using two CPU threads and GPU fraction 0.47 each:
- `gru128_momla16_label_e6_v1`, task `bl8c81p1y`: final all-valid 0.68796755 / B 0.68027175.
- `gru128_momla16_moments_e6_v1`, task `bnruh4rd4`: final all-valid 0.68810338 / B 0.68066413.
Metadata confirms identical architecture/configuration, 227,202 parameters, 10,207 train sequences and
9,480 optimizer steps; arguments differ ONLY in run name and magnitude-weight source. Treatment minus
control is +0.00039238 B. Relative to the original LA16 reference, treatment's delta is -0.00022347
and control's -0.00061585. Neither meets 0.68289. No bootstrap/seed replication was spent on this sub-gate
comparison; do not claim the small matched difference is significant. Use final epochs, not early peaks.
Decision: no fine-tuning, readout, export, archive or submission of either model. Better noncausal density
teacher WP and useful magnitude prediction did not translate to a qualifying causal student here.
Protocol/state: runs/moment_round.json; final report: runs/probes/moment_students_final.json.
No live moment-training tasks remain. Best validated calibrated B stays 0.68417; no submission-plan change.

Architecture/flow round, **complete; nothing qualified** (OFI and both minGRU variants below the gate):
1. `mingru128x4_la16_e6_v1`: four residual pre-normalized minGRU blocks, hidden/input 128, ordinary
   zero gate bias. Removes hidden-to-gate matrix dependence and permits parallel time scans in training.
2. `mingru128x4_tau512_la16_e6_v1`: same model, with initial channel retention times log-spaced from
   2 to 512 rows. Bias log(expm1(1/tau)) gives initial 1-z=exp(-1/tau); tests memory initialization,
   not a different teacher or a claim that longer memory must help.
3. `gru128_la16_ofi_e6_v1`: original GRU128x2 plus 22 ordinal multi-level queue-flow features (11 per
   instrument). Current/previous own-column price comparisons gate current/previous sigmoid(size)
   proxies. This is not a reconstruction of physical volume, ticks, or exact OFI. It is distinct from
   the existing held-price-event deltas and the tested spatial book encoder.

All use original LA16 mean targets, alpha 1, actual-label magnitude weights, P3+0.05, seed 0, holdout400,
six epochs, batch128, chunk1000, lr0.002 and wd1e-4. The two minGRU models share the same precision:
choose BF16 only if synthetic full-step timing is at least 20% faster than FP32 and finite-gradient /
float32-scan checks pass; otherwise FP32. Choose before any new B result, not from a B precision sweep.
OFI GRU stays FP32. Same final-epoch B >=0.68289 gate; no new calibration/export before qualifying.
At most two full GPU fits concurrently, resource check first, long jobs through blade-testlock.

Primary minGRU source: https://arxiv.org/html/2410.01201v3, Appendix B. The streaming implementation must
carry the actual positive hidden state, not reapply candidate activation g to it; zero-state handling,
parallel/sequential gradients and chunk equivalence need tests. Four layers with input/output projections
are intended to be near the old two-layer GRU parameter budget, not assumed equal until measured.
No paper result establishes finance-specific gains. Initial minGRU implementation commit 78a23d1 passes
41 new tests (including CUDA BF16); a synthetic regression subset passes 179 tests, not the full real-data /
engine suite. Actual parameters: minGRU4 228,226 versus GRU2 227,202. Ordinary-model rowwise output error
8.94e-7, chunked error 2.98e-7; FP32 block gradient difference 3.34e-6. FP32 log-prefix cancellation had
failed checks, so that initial log scan used FP64 arithmetic, contiguous time-last layout and 1000-row
prefix restarts with real carried state, not weakened tolerances. Initial batch16/T1000 forward+backward
(no optimizer) timings: GRU2 FP32 20.327 ms; minGRU4 FP32 160.020 ms / BF16 159.312 ms. Comparable parameter
count did NOT yield fast training here; BF16 shows no useful benefit in this kernel.
The bounded direct affine-scan attempt succeeded: commit 6ede4cb, 47 tests passing without relaxed
numerical tolerances. Time-last affine composition avoids log-prefix subtraction; the old log scan is
retained as a reference. Batch16 full-step (forward/loss/backward/AdamW) low-contention median improves
163.85 to 49.50 ms, 3.31x, but allocated memory grows 759 to 1016 MiB. BF16 is only 4.97% faster in the
stable window, below the fixed 20% rule, and full-model BF16/log-versus-affine differences are not
FP32-equivalent. Select **FP32 for both variants**.

Real-data batch128 smoke passes both tau0/tau512 across all 20 chunks: finite losses/gradients, FP32
states, peak 8.678 GiB allocated / about 9.2 GiB reserved. Per-step timings with extra finite checks under
contention are 1.62/1.90 s. A production CLI one-batch tau512 smoke takes 29.97 s for 20 optimizer steps,
too costly to extrapolate from batch16 alone. Do not silently change the effective batch to 16.

Exact sequence microbatch execution, commit d8e593a: `--batch 128 --micro-batch 16` retains the SAME global
per-target weight denominators across eight micros, then clips/steps AdamW and scheduler once per
original 1000-row chunk. This is not averaging independently normalized micro losses. Compact cloned
states retain the same truncated-BPTT boundaries without keeping whole scan activation buffers alive.
CPU float64 tests compare loss/gradients and three AdamW updates against the full batch, including
uneven micros, warmup-only carry and zero target weights; CUDA FP32 gradients also pass. Real CLI
instrumentation counts exactly 20 optimizer updates, not 160. Its one-batch train time is 8.88 s versus
29.97 s, with peak allocated/reserved 3.630/3.795 GiB. This single smoke under changing shared-GPU load
is indicative, not a whole-fit speed guarantee or model-quality result. Float32 accumulation order is
not bitwise identical. Report: runs/probes/min_gru_microbatch_execution_v1.json.

Final combined suite after affine scan, flow integration and microbatching: **288 passed**, no skips,
two existing warnings; 133 focused loss/microbatch/flow tests pass, basic lint passes. Default execution
is unchanged; the new micro path rejects unsupported loss/head/dropout/mixed-precision combinations.

Ordinal-flow helper commit 4509afc and integration 86ba458 add --fe-ofi, preserve disabled/default model
behavior, reject drop_cols bypass, and explicitly block unsupported export. All 30 flow tests pass;
60 related tests pass. The earlier legacy+flow suite passed **218 tests**, no skips, two existing
warnings, while intentionally excluding the active minGRU work. The final 288-test combined run above
now covers everything. New basic lint findings: zero in all four integration files. Full-batch real-data CLI smoke (batch128, 256 train / 8 valid sequences) passes with 230,018 model
parameters and GPU peak allocated/reserved 3.708/5.008 GiB. Smoke scores are not quality evidence.

OFI six-epoch full trial `gru128_la16_ofi_e6_v1` completes with exit0 (task `baq7nk3wt`): all-valid
0.68800045 / B 0.68146458, only +0.00057699 B over the original reference, below 0.68289. Not promoted;
do not fit a head/fine-tune or implement its CPU branch on this result. No replicated/significance claim.

After all checks and a fresh hardware check, both full minGRU fits were dispatched exactly once through
the existing persistent systemd queue workers, each with two compute threads, GPU fraction0.47 and
blade-testlock. They use FP32, effective batch128, micros16 and the original six-epoch protocol above.
Both live metadata files confirm 228,226 parameters, 10,207 training sequences and 9,480 scheduled
optimizer updates; arguments differ ONLY in run name and initial retention spectrum. Both stdout logs
show active training beyond batch20 of epoch0. Persistent workers avoid an arbitrary two-hour training
cutoff; at most two full fits run together.
State/protocol: runs/architecture_round.json. The original queue observer manifest was append-only
extended from 11 completed jobs to 13 (adding only these two minGRUs; standalone moment/OFI runs stay
separate). Observer task `b05271hz4` reached its maximum two-hour runtime and was stopped. It was NOT
restarted, following the runtime completion notice. This killed only the observer, not the persistent
training processes; do not restart either fit or apply the older observer-rearming recipe below.

Health check 2026-10-27 16:42 UTC: both workers active, no minGRU END records yet, and both stdout files
updated within 40 seconds. Each has 4/6 complete epoch records: ordinary-gate B 0.68027787, tau512 B
0.67999288. These are PARTIAL scores, not final results or promotion decisions. The remaining epochs
continue under the existing workers. No live score observer remains; on the next thread wake, inspect
queue exit codes and all six records directly before applying the unchanged gate. Current protocol and
last-check state are in runs/architecture_round.json. No new minGRU B score has been used for selection.

Final (both END(0) at 17:22 UTC, six epoch records each): ordinary-gate minGRU4 all-valid 0.68781 /
B 0.68100 (+0.00011 vs reference); tau512 0.68736 / B 0.68033 (-0.00056). Neither reaches 0.68289; not
promoted, no head/export work. A parameter-matched parallel recurrence lands on the same plateau as GRU,
LSTM, GRU192, book encoder and OFI inputs, so the plateau is not a recurrent-cell limitation.
References: https://arxiv.org/html/1011.6402v3 and https://arxiv.org/html/1907.06230v2.
Those studies relate flow to contemporaneous price changes, not this competition's future anonymized
targets. Strictly increasing within-column price transforms preserve comparisons, but clipping can hide
changes and separate size transforms destroy physical units; sigmoid is only a fixed bounded proxy.
Both new inference paths remain export-blocked until explicitly implemented and parity-tested.

Live manifest: runs/ambitious_round.json. Monitor state: runs/ambitious_watch.json. The local monitor
reports completed jobs, threshold crossings, failures and stopped workers; re-arm after expiry with:
`python -I /tmp/cprof/watch_ambitious_round.py /home/mysterious/storage/github/wnn-connectome`.
Use a background monitor, not repeated assistant polling. Do not treat an early threshold crossing as a
completed six-epoch result. GPU was fully busy but sampled at ~442 MHz / 48 W with SW Power Cap active,
AC online and the system already in performance mode; throughput is slower than the earlier runs.
No shared machine power/clock settings were changed.

First quiet-monitor expiry: both workers are healthy and still progressing, with two complete epochs
of each long initial run; no six-epoch student result yet. The 192-wide student is substantially slower
than 128, so do not infer all queued student runtimes from it. A bounded, concurrent-load precision
probe (batch 16, chunk 1000, two repeats) measured FP32 / BF16 seconds per forward/backward/AdamW chunk:
128 width 0.0766 / 0.1318; 192 width 0.4564 / 0.6655. BF16 was slower here; keep the preregistered FP32
student trials unchanged rather than confounding them with a precision switch. The watcher now also
emits progress every two completed epochs, while preserving final-result and failure reporting.

Stronger delayed-label reconstruction probe: also **negative**. On the same 400 sorted B sequences
and old LSTM base as the earlier oracle (sample base 0.66914), LA64 reconstructed labels correlate
0.82581 with truth; LA256 labels 0.93492. Nevertheless every tested bias/affine correction loses:
LA64 best tested delta -0.00340, LA256 -0.01075. Only legal delays were tested (LA64: 64/256/1024;
LA256: 256/1024), with four half-lives and two shrinkage strengths from the existing grid. Generator
metadata was checked: centered=False, declared lookahead matches 64/256. This does not justify spending
on a compact reconstructor for that fixed update family. It does not reject all learned online adaptation.
Log: runs/probes/oracle_stronger_labels.log. scripts/delayed_label_oracle.py now accepts explicit delays
and rejects any delay shorter than the declared generator lookahead; prefix/negative-control tests cover
why that restriction is necessary. The 7 new oracle tests and 7 tree-readout tests pass. Final combined
suite after these probes: **110 passed**, with the existing read-only-array and LightGBM sliced-array
memory warnings. No new submission candidate from either CPU-side branch.

### Column structure: anonymization mixes variables within each 11-column block (2026-10-27)

Measured on raw train/valid rows (32-48 spread train sequences for statistics; 150 train + 40 valid
sequences for the structural checks). Within each instrument, the documented groups are real, but the
columns inside an 11-column block are NOT ordered book levels:
- Each 11-column price block takes one joint discrete state per row. In every checked block, the number
  of distinct 11-vectors equals the number of distinct values of each single column (e.g. 23 / 23 in
  train sequence 123; 17 to ~780 elsewhere), and all 11 columns change on exactly the same rows.
- Yet within-sequence orderings of those states agree (up to reversal) in only 6.6% of 7,210 column
  pairs, so the columns are not monotone transforms of one scalar. Each column predicts the others with
  R2 0.977-0.9995 but not 1. Singular values fall steeply (relative 1, 0.29, 0.17, 0.07, ...). Pooled values
  are near-continuous (~9,000-9,900 distinct values per column over 190 sequences), not a global tick grid.
  This is consistent with random mixtures of correlated level prices; the exact transform is unknown.
- The two price blocks of an instrument change on the same rows 94-100% of the time, with joint states
  only slightly above either block's own count: the whole 22-column price group is close to one discrete
  book configuration that occasionally changes shape.
- Volume blocks: when any column of an 11-column block changes, all 11 change on 96-100% of such rows.
  Each column predicts the others with only R2 0.26-0.64, so they carry distinct information, but no
  column is a single level's size. Diff correlations, mean levels and signs are permuted/flipped,
  identically for both instruments (column means agree to ~0.01).

Consequences. (1) `connectome/book.py` convolved over an arbitrary mixture axis, not book depth. (2) The
22 ordinal "OFI" features compared mixture coordinates and paired price column j with volume column j
by position; that pairing has no established meaning here. Their small B gains (+0.0008 / +0.0006)
are empirical results for those transforms, not tests of spatial book geometry or Cont-style OFI. (3)
Bid/ask mirror augmentation is not definable in raw coordinates without identifying a mapping between
the two blocks' mixtures; no valid mapping was found, so it is not run. (4) A linear input layer already
spans any linear unmixing, so exact recovery would matter only for per-level NONLINEAR features. A
possible route is lattice/ICA unmixing of discrete price diffs. This is unproven and deprioritized
until the diversity/anatomy probe below shows where remaining error lives. The old note "price columns
take ~10 distinct values per sequence" is too narrow: counts vary from ~17 to ~1,600 per sequence.

### Target timescale and horizon (2026-10-27, CPU, train scored rows)

- Targets change in short runs (rows between changes: median 2, mean 7.5, p90 11) but are smooth:
  autocorrelation 0.971 / 0.836 / 0.577 / 0.249 / 0.047 / -0.04 at lags 1 / 16 / 64 / 256 / 1024 / 4096.
- Between-sequence share of target variance is small (unweighted 0.052 / 0.04); sequence-mean levels of
  t0 and t1 correlate only -0.142 although the rows correlate -0.80. Means -0.28 each, skew +0.32 / +0.36.
- Per-sequence half-life: median 83 rows (CV 1.24) or 6.5 instrument-0 events (CV 1.79). Row half-life
  falls with event density (corr of logs -0.654) while event half-life rises slightly (+0.168). The
  horizon is fixed neither in rows nor in i0 book events, so a pure event clock is not obviously right.

### Where the remaining error lives: 25-student anatomy and level probe (2026-10-27)

scripts/student_anatomy.py over 25 causal students' last.pt (all valid, TF32 off; every individual B
matches its log within 1e-6). Report: runs/probes/student_anatomy_v1.{json,npz}.
- **Little variance left to average.** Pairwise prediction correlation on B: median 0.9936, min 0.981.
  Equal-weight all-25 ensemble B 0.68243; Caruana selection on A only (6 distinct models) B 0.68297,
  +0.00208 over gru128_la16a1_e6 (sequence bootstrap 95% [+0.00137, +0.00306]). Below the +0.003 bar
  for ensemble/born-again distillation: the error is shared bias, not student variance.
- **Sequence level matters.** Replacing each sequence's |y|-weighted mean prediction by the realized mean
  (oracle) lifts B 0.68089 -> 0.71687. Student levels correlate 0.844 / 0.875 with realized levels and
  are under-dispersed (sd ratio 0.80 / 0.85); level-only predictions score 0.37, within-only 0.57.
- Position (10 equal buckets) shows no warm-up trend (0.650-0.705, unordered). Event density does:
  i0 change-rate terciles score 0.625 / 0.649 / 0.734 (low / mid / high). Covariance is not concentrated
  (top 10% of rows carry 30% of it).
scripts/level_probe.py (ridge fit on A, scored on B by exact level replacement; not causal, diagnostic):
- Rescaling the student's own levels: B 0.68117 (+0.0003). Adding density: 0.68187 (+0.0010).
- Whole-sequence input summaries (112 means, stds, mean |row change|; NON-causal) add nothing (0.68060);
  alone they reach level corr only 0.77 / 0.79. First-2,000-row summaries hurt (0.67221, overfit).
- Lookahead-teacher levels do know more: corr 0.871 / 0.894 (LA16) and 0.909 / 0.930 (LA64); student +
  LA16 level gives B 0.69116, + LA64 0.70020.
Conclusion: the missing level is future information carried by the teachers' lookahead, not a static
long-memory sequence context the student fails to compute. Sequence-summary inputs or a level head on
input statistics are unlikely to move B; this rules out the cheap version of "long context" fixes.
Teacher lookahead ladder (B): causal TCN128 on labels 0.674 (= label GRU 0.675, so the TCN architecture
adds nothing causally), LA8 0.715, LA16 0.743, LA32 0.781, LA64 0.832, LA256 0.935, centered (+-512) 0.990.
The target is close to a deterministic function of the next few hundred rows of inputs.
Instrument-swap augmentation is NOT valid: gru128_la16a1_e6 on 64 valid sequences scores 0.711 / 0.700;
with instrument blocks 0:52 and 52:104 swapped it predicts the swapped targets at -0.23 / -0.17 (and the
original targets at 0.47 / 0.41). Both targets are tied to instrument 0 (i1 price diffs have ~0
contemporaneous correlation with either target); the 8 extra columns do not split 4 + 4 by instrument.

Other zero-cost ideas from the ChatGPT Deep Research report (runs/research/chatgpt_deep_research.md),
tested on anatomy moments or 128 valid sequences, all negative:
- Per-sequence reliability scaling: a sequence's within-sequence calibration slope (y on p) barely
  persists between its halves (split-half corr 0.10); applying first-half slopes to the second half
  lowers B at every shrinkage (0.69165 -> 0.68856 at 25%, 0.63957 at 100%).
- Causal EMA smoothing of predictions: lowers B at every alpha/mix (-0.00015 to -0.031). Prediction
  lag-1 autocorrelation 0.93 is already below the target's 0.97; the fast part is signal.

Sequences are partly consecutive cuts of longer recordings (2026-10-27): a sequence's last row is often
much closer to another sequence's first row than first rows are to each other, and matched pairs keep
the price state (78% vs 68.5% for an ordinary in-sequence step) and 200-row feature means (median 2.8-3.5
vs 8.8 for random pairs) across the boundary. Mutual-best links with a 2x margin cover 17% of sequences
(30% at 1.5x); chains average 1.2-1.4 sequences (max 13). **No link crosses train/valid at any margin**,
so valid comes from separate recordings, consistent with the period classifier. Only 11.8% of B
sequences share a confidently linked chain with an A sequence, so A->B fine-tune gains carry limited
in-recording leakage. Chains give no inference-time gain (sequences are scored cold); they are not used
for any submitted input. Chain ids: runs/probes/chain_{ids,next}_m2.npy (indices: train then valid).

Valid-period teacher adaptation (scripts/adapt_teacher.py, 2-fold cross-fit on A, 4 epochs lr 3e-4,
true-mask weights): teacher LA16VA barely improves (A out-of-fold 0.7542 -> 0.7546, B 0.7427 -> 0.7438).
Students fine-tuned on A from gru128_la16a1_e6 (4 epochs, lr 3e-4, batch 64), B at the final epoch, 3 seeds:
| teacher | alpha 0.5 | alpha 1.0 |
|---|---|---|
| LA16 | 0.68262 / 0.68266 / 0.68263 | 0.68158 / 0.68166 / 0.68154 |
| LA16VA | 0.68202 / 0.68214 / 0.68207 | 0.68146 / 0.68138 / 0.68139 |
The adapted teacher is consistently worse (paired -0.00056; seed spread ~0.00004): rejected. Within the
valid fine-tune, more true-label weight is better (alpha 0.5 beats 1.0 by +0.00105), so lower alphas are
being checked. Report: runs/teacher_adapt_LA16VA.json; runs/ftA_*.
Label share in the valid-A fine-tune, LA16 teacher, mean of 3 seeds: alpha 1.0 0.68159, 0.5 **0.68264**,
0.25 0.68239, 0 (labels only) 0.68174. The existing alpha 0.5 is the optimum; no change.

Ensemble distillation (2026-10-27): ENS6 = the A-selected Caruana ensemble of the anatomy probe (gru192_la16,
la16_book, la16ens, momla16_moments, momla16_label, la64a1; weights 2/7, 1/7 x 5; last.pt; B 0.68297),
written with scripts/teacher_preds.py. Reference six-epoch GRU128 protocol, train only, final epoch:
- `gru128_ens6_e6` (ENS6, alpha 1): all-valid 0.68938 / **B 0.68236** (+0.00147 vs 0.68089); best train-only
  single so far, below the 0.68289 gate. It keeps ~70% of the ensemble's gain at single-model cost; its
  final train loss 0.0018 shows a GRU128 fits a causal teacher almost exactly, so teacher quality, not
  student capacity, is now the limit. Epoch path 0.67839 -> 0.68236 (reference 0.674 -> 0.68089).
- `gru128_mix_la16_ens6_e6` (0.5 LA16 + 0.5 ENS6): 0.68899 / B 0.68189.
B is clean of selection: ensemble members and weights were chosen on A only.
Full local pipeline on gru128_ens6_e6 (last.pt): valid-A fine-tune (4 epochs, lr 3e-4, alpha 0.5) B 0.68376 /
0.68380 with the LA16 teacher (seeds 0/1) and 0.68376 / 0.68384 with ENS6; plus the base's A-fit readout
**0.68484 (LA16) / 0.68487 (ENS6)**, the new best validated B (previous 0.68417). The gain shrinks along the
pipeline: +0.00147 base, +0.0011 fine-tuned, +0.0007 with head. Head file runs/heads/ens6_A.npz.
Fine-tune schedule at alpha 0.5 (LA16 student, 3 seeds): 2 epochs 0.68234, 4 epochs 0.68264, 8 epochs 0.68264,
lr 1e-3 for 4 epochs worse (0.68146 / 0.68174 / 0.68176). Keep 4 epochs at lr 3e-4.
Production: `gru128_ens6_ftall` (all-valid fine-tune, ENS6 alpha 0.5) and all-valid base readout
runs/heads/ens6_all.npz (in-sample all-valid 0.70074 -> 0.70271; not evidence). Packed with the train-only
base as slots 4-5 of the 2026-10-28 plan. Two GRU256 teacher members (LA16, LA16ENS targets) are training
for a stronger second-generation causal ensemble teacher.
Public leaderboard 2026-10-27 ~18:30 UTC: 1st 0.67434, 10th 0.67106, 50th 0.66617; ours 0.66004 (217/5526).

### Why the steps are small, and memorization in the distillation chain (2026-10-28)

Arithmetic. Seven train-only submissions give public = all-valid - 0.027 to 0.029, and the ENS6 student just
transferred its local gain at ~1.2x, so all-valid remains a reliable guide for train-only changes. A valid
fine-tune adds +0.0024 to +0.0033 on top. First place (0.67434) therefore corresponds to a train-only all-valid
of roughly 0.697-0.700; our best is 0.68938 for an exportable GRU128 (0.68979 for gru256_la16ens_e6). The gap
is about +0.008 to +0.010 all-valid. Since 2026-10-27 every change has been worth +0.001 to +0.005: students
agree at 0.9936, a GRU128 already copies its causal teacher (train loss 0.0018), seed noise is 0.0004-0.0007,
and most single changes miss the +0.002 gate. Iterating on the same teacher family cannot close +0.008.

Memorization (scripts/memorization_probe.py). Two bagged four-epoch GRU128s each left out a different 20% of
train; scoring both on each one's exclusive sequences (600 per side, |y| x P3 weights) cancels sequence
difficulty. In-bag advantage: **+0.01654** (gru128_bag1 vs bag2) and **+0.0167** (bag2 vs bag3). It is mostly
within-sequence (correlation of within-sequence deviations 0.601 out-of-bag, +0.0187 in-bag) with a smaller
level part (level correlation 0.913 out-of-bag, +0.0082). A label-trained student fits row-level patterns
specific to its own sequences, worth as much as the whole gap to first place.
Consequence for distillation: every train-sequence target written by LA16, T12 or ENS6 is an in-sample
prediction of a model that fitted those labels, and students copy those targets almost exactly. Cross-fitting
(each train sequence labelled by a fold model that never saw it) removes this; stacking and Kaggle OOF
practice do the same. An unpaired check (cached teachers on 400 holdout vs 400 in-sample sequences) is
confounded: three random 400-sequence samples of ENS6 differ from the holdout by -0.0157 / +0.0032 / +0.0054.
Running (runs/oof_round): four LA16 TCN fold teachers (runs/tcn_la16_f4_{0..3}, same config as tcn_la16,
75% of train each), merged by scripts/oof_teacher.py into LA16OOF (holdout and valid get the fold mean), then
the reference six-epoch GRU128 student gru128_la16oof_e6. Control: gru128_la16a1_e6 0.68797 / B 0.68089 (seed 1
0.68778 / 0.68104). Gate +0.002 B. If it passes, the next step is an out-of-fold ensemble teacher (fold
students trained on LA16OOF, merged the same way) instead of ENS v2 from in-sample members.
GRU256 members finished: gru256_la16_e6 0.68878 / B 0.68166 and gru256_la16ens_e6 0.68979 / **B 0.68328**,
a single model above the ENS6 ensemble (0.68297); capacity helps once targets are smooth, but a GRU256 costs
~4x a GRU128 per row on the scorer.
GRU256 in faster weight formats (gru256_la16ens_e6, local CPU7, 10 valid sequences, tools/bench.py): fp32
separate 57.2 us/row, fp32 fused 70.0, int8 fused 42.3 (WP on those rows -0.0014), bf16 fused 44.7
(lossless). Scaled by the GRU128's 2.26 local-to-scorer ratio: ~85 / ~63 / ~66 min. GRU256 does not fit
the 60-min limit in any format.
Throughput: the GPU runs at a software power cap of ~40 W (SM 442 MHz, nvidia-powerd, on AC; limit 150 W).
Fold-teacher epochs take ~20 min where runs/tcn_la16 took 6.5 min. This is a machine setting and was not changed.
Fixed 02:09 UTC: the MSI controller was in `comfort` (/sys/devices/platform/msi-ec/shift_mode). The user set
`turbo` and restarted nvidia-powerd. The GPU now draws ~150 W at 2.2-2.6 GHz, and a TCN fold batch takes
0.48 s instead of 2.1 s (4.4x). Timings above 02:09 UTC on 2026-10-28 are throttled.
LA16OOF merged 02:23 UTC (runs/oof_LA16OOF.json). TCN fold memorization is small: in-sample minus out-of-fold
score on 200 sequences per fold +0.00264 / +0.00224 / +0.00396 / +0.00228, mean **+0.0028**, about 1/6 of the
label-trained GRU128's +0.0165. Fold teachers (75% of train) score B 0.7401-0.7415 vs tcn_la16 0.7427. The
chain's students are pure distillation (alpha 1.0) from this teacher family, so in-sample targets inflate them
by at most ~0.003, and the 75%-data fold models lose ~0.0015 in exchange. Prediction for gru128_la16oof_e6,
written before it finished: B within -0.001..+0.001 of 0.68089, below the gate. If so, memorization explains
why label-trained students lose to distilled ones, not why the distilled chain plateaus.
Outcome (02:33 UTC): gru128_la16oof_e6 **0.68811 / B 0.68112**, +0.00023 B over gru128_la16a1_e6 and +0.00008
over its seed 1: inside the prediction, below the gate. Cross-fitting the teacher is not a lever. The S1OOF step
(runs/oof_round/ens_oof.sh) is cancelled: on train it would be one fold student per sequence, i.e. born-again
distillation from a single student, which already gave nothing. The four fold students
(gru128_la16oof_f4_{0..3}) are kept for out-of-fold diagnostics. Distilled students sit at the teacher's
causal limit; the next gain has to come from a better teacher or new information in the inputs, not from
cleaner targets of the same teacher.

### Online-teacher round (2026-10-28, pre-registered)

research/online-teacher-kd (f1ce26f, 2316414, 8cca367, eb0cf16) is cherry-picked onto this branch; 56 related
tests pass. Three six-epoch GRU128 students, otherwise the control's command (gru128_la16a1_e6, B 0.68089, seed
1 0.68104). Gate: B >= 0.68289.
1. gru128_la16_fkd32_e6: cached LA16 outputs plus feature KD (32 whitened PCA components of the frozen
   tcn_la16 penultimate features, weight 0.1). Prediction B +0.000..+0.001: the student already copies the
   outputs, and the features carry the same lookahead information it cannot use causally.
2. gru128_la16on_dd20_e6: the frozen tcn_la16 recomputes targets on every augmented batch (--distill-online)
   with event-density drop 0.2. The labelled version of this augmentation was neutral (B 0.67587 vs 0.67511)
   because labels ignore the dropped rows; here the targets follow the input. This is the only run that adds
   new teacher-consistent samples. Prediction B -0.002..+0.002.
3. gru128_la8to16_e6: curriculum LA8 for two epochs, then LA16 for four. Prediction B -0.001..+0.001.

Outcome (02:56 UTC), all inside their predictions, none near the gate:
| run | all-valid | B | B vs control |
|---|---|---|---|
| gru128_la16on_dd20_e6 (online teacher, density drop 0.2) | 0.68771 | 0.68048 | -0.00041 |
| gru128_la16_fkd32_e6 (feature KD 32, weight 0.1) | 0.68795 | 0.68094 | +0.00005 |
| gru128_la8to16_e6 (LA8 -> LA16 curriculum) | 0.68810 | 0.68102 | +0.00013 |
With the cross-fit run, four different target-side changes to the same LA16 teacher all land within
+-0.0005 B of the control, which is seed noise. A GRU128 student of the LA16 family is at its limit; the only
changes that have moved it are a better (ensemble) teacher, ENS6 +0.0015 B, and capacity, GRU192 +0.0008 and
GRU256 on LA16ENS +0.0024 B.

Next candidate (combine the two that moved): gru192_ens6_e6 = GRU192 distilled from ENS6 with the
gru128_ens6_e6 recipe, then gru192_ens6_ftall = its all-valid fine-tune with the gru128_ens6_ftall recipe.
Prediction: B 0.6830-0.6840 for the train-only model (gru128_ens6_e6 0.68236), public about +0.001 over
0.66404 after the fine-tune. Submit only if the export passes parity and its local CPU time projects under
~40 min on the scorer (GRU128 is 24.5 min).
Local CPU7 timing, 20 sequences: gru128_ens6_ftall 16.76 us/row, bench_gru192_la16_e6 28.72 us/row. Scaled by
the GRU128's real scorer time (24m51s for 11.0 local min), a GRU192 projects to ~43 min.
Outcome (03:19 UTC): gru192_ens6_e6 **0.68966 / B 0.68226** vs gru128_ens6_e6 0.68938 / B 0.68236; fine-tuned
gru192_ens6_ftall 0.70086 / B 0.69390 (in-sample) vs gru128_ens6_ftall 0.70074 / 0.69379. Prediction missed:
capacity adds nothing on ENS6. ENS6 is an ensemble of causal GRU students, so a GRU128 already reaches it
(train loss 0.0014); capacity only helped on lookahead teachers, whose targets a causal model cannot fully
reach. Not exported, not submitted.
Every student so far, B by teacher and width:
| teacher | GRU128 | GRU192 | GRU256 |
|---|---|---|---|
| LA16 (TCN, lookahead 16) | 0.68089 | 0.68172 | 0.68166 |
| LA16ENS (lookahead ensemble) | 0.68167 | | 0.68328 |
| ENS6 (causal student ensemble) | 0.68236 | 0.68226 | |
The whole paradigm sits in B 0.681-0.683; first place needs roughly +0.01 all-valid more.

### Error anatomy: ENS6 vs future-seeing teachers on valid B (2026-10-28)

scripts/error_anatomy.py splits the global weighted Pearson additively over buckets of scored rows (exact
shares of the gap), output runs/anatomy.json. ENS6 t0/t1 0.67935 / 0.68659; LA16 0.74063 / 0.74471; LA64
0.82944 / 0.83398. Gap shares, t0 (t1 is the same pattern):
- **Row type**: 60% of target variance sits on quiet rows (no i0 mid change, no trade-column change), and
  quiet rows hold 88% of the LA16 gap (0.0537 of 0.0613) and 86% of the LA64 gap. On mid-change rows the gap
  is 0.0016. The causal model is nearly teacher-level when an event has just happened; what it cannot do is
  anticipate the next one during quiet stretches.
- **|y| size**: relative to variance share, the gap is heaviest between the 95th and 99th |y| percentile
  (35% of variance, 46% of the LA16 gap) and lightest in the top 1% (28% of variance, 7% of the gap).
- **Position** and **volatility**: the gap is proportional to each bucket's variance share; early rows
  (99-500) are not worse. No sign that longer memory or a regime is missing.
- **Calibration**: a per-bucket affine map fitted on A (position, volatility quintile, row type) changes B
  by -0.0004..+0.0001. Scale and offset are not the problem.
So the remaining causal error is anticipating moves out of quiet stretches, not memory, regime or
calibration (caveat from the Sol review: (x0+x11)/2 may not be a physical mid, and quiet rows can still
carry volume and i1 changes). Any gain has to come from features or structure that predict when and which way the book
breaks; distillation tweaks cannot add that.

### Tick classes (independent review by GPT-6.1 Sol, 2026-10-28; scripts and report in /tmp/sol_connectome)

Both targets of a sequence lie on one sequence-constant lattice with step q in {0.125433, 0.241330,
0.468536, 0.656868}: four latent classes (assets or normalisation families). Train mix 12.3/11.9/32.9/43.0%,
valid 21.3/18.5/23.0/37.2%. A small tree router on the 99 warm-up rows recovers the class with 99.79%
accuracy on valid (causal). Class arrays copied to runs/probes/{train,valid}_tick.npy and
valid_router_class.npy. Sol also found: A-fitted affine/cubic/oracle-class calibration of ENS6 changes B by
-0.00007/-0.00002/+0.00016; class-routed selection among the 25 existing students loses 0.00017; no simple
endpoint formula for the targets; pure `--loss corr` drops row weights (train.py:559-560, unused path).
ENS6 within-class WP on B (t0; t1 alike), share of metric weight, and LA16 for reference:
| class (q) | B seqs | weight share | ENS6 | LA16 |
|---|---|---|---|---|
| 0 (0.125) | 188 | 0.27 | 0.800 | 0.849 |
| 1 (0.241) | 188 | 0.17 | 0.774 | 0.833 |
| 2 (0.469) | 203 | 0.09 | 0.736 | 0.783 |
| 3 (0.657) | 358 | 0.48 | **0.433** | 0.545 |
Class 3 is the weak spot and half the metric weight: its within-class WP is ~0.35 below the others, and
its LA16 gap (0.11) is twice theirs. +0.01 within class 3 is worth roughly +0.005 globally.
Test (pre-registered): fine-tune gru128_ens6_e6 for 2 epochs at lr 3e-4 on LA16ENS (alpha 1.0), either on all
train (control gru128_ens6_ft_pool) or resampled from one class only (gru128_ens6_ft_tick{0..3},
--seq-weight TICK{k}); route each B sequence to its class specialist by the causal router. Prediction: class 3
specialist +0.005..+0.02 within-class over the control's class 3; routed global B -0.001..+0.004 vs the
control. Gate: routed B >= control + 0.002.
Outcome (04:52 UTC, scripts/class_route_eval.py): control gru128_ens6_ft_pool B 0.68272; routed specialists
B 0.68329 (+0.00057, router 99.79% on B). Within-class, control -> specialist: class 0 0.80615 -> 0.80694,
class 1 0.77490 -> 0.77632, class 2 0.73438 -> 0.73452, class 3 0.42862 -> **0.42925**. Prediction missed:
specialising does not move class 3. The pooled GRU already separates the classes; class 3 is hard, not
under-served.
Target values per class (60 B sequences, scored rows, in units of q): class 3 t0 is 0 on 37% of rows, -1 on
33%, -3 on 13%, +1 on 9%; odd multiples dominate in every class (57-71%) and both targets lean negative
(class 3 means -0.41 / -0.66 q). corr(t0, t1) on scored rows is strongly negative: -0.62 / -0.70 / -0.85 /
-0.90 for classes 0-3. Scored rows per sequence: 2253 / 1581 / 620 / 2589. Consistent with t0 and t1 being
opposite-side outcomes that include a spread-like cost (e.g. future price vs current ask, current bid vs
future price), not yet verified.
Sol round 2 (/tmp/sol_connectome/r2/REPORT.md): the spread-cost reading does not hold up simply. t0+t1 > 0
on 31/23/6/2% of scored rows by class, and identical current i0 price states give different sums; ticks,
spread and top queues are not recovered from the normalised columns. Class 3: zero targets carry no weight
and ~88% of its centred weighted variance sits at |y/q| >= 2, so it is a tail-direction problem; ENS6
weighted sign AUC 0.794/0.780, explaining 18.7%/18.2% of weighted variance (LA64 ~49%). Current/previous
price blocks explain 87-89% of class-3 target increments, but a causal increment tracker loses 0.0015
within class 3 (errors accumulate into the level). A bounded i0 volume-contrast readout adds +0.0007 sampled
B with intervals crossing zero (like earlier readout heads that gave 0 public). Remaining ideas, both with
central expectation ~0: an asynchronous per-instrument residual branch (-0.002..+0.003) and weighted
sign/conditional-size heads (-0.001..+0.002). Neither reviewer found a measured path to +0.008.

### Deep research round 3 (Sol, web allowed; /tmp/sol_connectome/r3/REPORT.md, 2026-10-28)

External market data is ruled out by the rules (FAQ: train only on the provided parquet files; pre-trained
models only if public and free of market data). Measured: next i0 price-event arrival/mark is very
predictable causally (16-row arrival AUC 0.954, mark-sign AUC 0.939 on B), but a readout of those
probabilities on top of ENS6 adds only +0.0005 class-3 WP (95% -0.0028..+0.0034); the true future event
would add +0.080. Guessed bid/ask mirrors fail distribution checks (held-out discriminator AUC 1.0 / 0.999 /
0.903), so no mirror augmentation. Literature (queue imbalance, OFI, queue-reactive and Hawkes models, DeepLOB,
TransLOB, Sirignano-Cont pooled models, LOBCAST) needs physical queues we cannot recover, or reports
benchmark gains that did not reproduce. Finished Predictorium (same targets/metric): validation did not
predict LB, simple averages beat fitted blends, GRU256 overfit, mixup on 30% of batches reported +0.003, a
public top-3 fell to 12th on the private set. Three experiments, central expectations ~0:
1. Multi-horizon next-event supervision (training-only aux head on the GRU state): 0..+0.001, range -0.002..+0.004.
2. Same-class sequence mixup with weight-correct targets: ~0, range -0.003..+0.003.
3. Joint train + valid-A refit (J) vs the staged A fine-tune (F): local -0.002..+0.002; buys transfer
   evidence for the final dataset.
1 and 2 are being implemented by Sol in a worktree. 3 needs no code.
Holdout reference (scripts/holdout_eval.py; train holdout = 400 unseen train sequences, |y| x P3 weights):
gru128_ens6_e6 B 0.68236 / holdout 0.67076; F = ftA_ens6base_ENS6_a0.5_s0 B 0.68376 / 0.67097 (seed 1
0.68384 / 0.67087). J = gru128_ens6_jointA (6 epochs from scratch, train ENS6 alpha 1 + valid A alpha 0.5,
true mask, valid repeat 1). Decision rule (Sol's): keep J if its B is within 0.001 of F and its holdout
improves, or B >= F + 0.001 with holdout no worse than -0.0005. Prediction: B 0.6825-0.6840, holdout
0.6705-0.6715.
Outcome (06:41 UTC): J **B 0.68240 / holdout 0.67079**, i.e. the train-only base (0.68236 / 0.67076): at
valid repeat 1 the 936 A sequences are 8% of each epoch and change nothing. F stays ahead by 0.0014 B with
the same holdout. J fails the rule; not worth a public slot. Valid data helps only as a final, focused
stage.
Weight soup of the two A fine-tunes (seeds 0 and 1, one base): B 0.68384 / holdout 0.67096, equal to the
better single; fine-tunes from one base at lr 3e-4 are too close for a soup to matter. Seeds 1 and 2 of the
base and of its all-valid fine-tune (gru128_ens6_e6_s{1,2}, gru128_ens6_ftall_s{1,2}) are queued to measure
public seed noise before any paired public comparison.
Seeds (scripts/holdout_eval.py), B / train holdout: base s0 0.68236 / 0.67076, s1 0.68202 / 0.67063, s2
0.68169 / 0.67101 (B spread 0.0007); all-valid fine-tunes (B in-sample) s0 0.69379 / 0.67062, s1 0.69451 /
0.67165, s2 0.69458 / 0.67185.

Experiments 1-2 (Sol's implementation, research/event-supervision-mixup, cherry-picked as f1b961d and
b7076dc; 86 related tests pass, full suite 384 passed in Sol's worktree; flags off reproduce a byte-identical
checkpoint). Runs, all seed 0, judged with scripts/holdout_eval.py:
- event_aux_s0 vs event_control_s0: init gru128_ens6_e6, 2 epochs, lr 3e-4, batch 64, target 0.5 ENS6 + 0.5
  labels, with or without --event-aux. Prediction B 0..+0.001 over the control.
- seq_mixup_s0 vs seq_mixup_control_s0: the gru128_ens6_e6 recipe from scratch, with or without --seq-mixup.
  Prediction B -0.003..+0.003, central 0.
Gate (Sol's): B >= control + 0.001, neither target worse, train holdout no worse than -0.0005; then a second
seed before any public test.
Outcome (07:13-07:36 UTC), B / train holdout:
| run | B | holdout | vs control |
|---|---|---|---|
| event_control_s0 | 0.68322 | 0.67264 | |
| event_aux_s0 (multiplier hit the 0.05 clamp; ~3% of the main gradient instead of 20%) | 0.68311 | 0.67254 | -0.0001 / -0.0001 |
| event_aux20_s0 (--event-aux-max 1.0, multiplier 0.374, the intended 20%) | 0.68249 | 0.67215 | -0.0007 / -0.0005 |
| seq_mixup_control_s0 (= gru128_ens6_e6 exactly) | 0.68236 | 0.67076 | |
| seq_mixup_s0 | 0.68160 | 0.67054 | -0.0008 / -0.0002 |
Both mechanisms rejected: the event head learns its task (CE 0.61 -> 0.56) but the stronger it is, the worse
the forecast; mixup hurts slightly. All three of Sol's round-3 experiments failed.
Side result: event_control_s0 itself (2-epoch train-only fine-tune of gru128_ens6_e6 on 0.5 ENS6 + 0.5
labels) gains +0.0009 B and +0.0019 holdout over its base. Chained with the valid-A fine-tune (ftA_trlab_s0,
same recipe as F): B 0.68404 / holdout 0.67195 vs F 0.68376 / 0.67097, i.e. +0.0003 B (inside the 0.0007
seed spread) and +0.0010 holdout. Below the gate; a possible robustness gain, not a local one.
The machine rebooted at ~07:30 UTC: /tmp was wiped, so /tmp/sol_connectome (Sol's three reports and probe
scripts) is gone; the numbers quoted in these notes are what survives. Queue workers were restarted.

## Bottleneck audit and layer probes (2026-10-28, executed)

Decision record and source-backed options: [DIAGNOSIS.md](DIAGNOSIS.md). The objective is a prize-winning
improvement, not preserving the current rank. Existing checkpoints/submission stay unchanged.

Corrections to earlier interpretations: a plateau across tested models, low teacher-imitation loss,
flat error by sequence position, and failed summary probes do NOT establish a universal causal ceiling
or prove that no useful memory/representation is missing. Two almost-identical public seeds do not
establish negligible seed noise. Class metric-weight share is not gradient/update share, nor does a
within-class correlation change convert exactly to global Pearson by multiplying by that share.

`scripts/gradient_audit.py`: frozen gru128_ens6_e6, 256 sequences each from fitting train, train holdout
and B; original batch128/chunk1000, windows 0/9000/19000, full prefixes. Class gradients retain the
original full-batch denominator and reconstruct the complete gradient within relative 8.16e-7 across
18 checks. Class-3 norm/full-gradient norm spans 0.29-0.95 (not additive shares); no consistent severe
class conflict. B label-gradient cosine P3 vs exact mask 0.728-0.975, median 0.910. No production gradient
hits clipping in this frozen replay. Label gradients greatly exceed tiny imitation gradients, but this
can be noise/calibration, not exploitable signal. No Adam state was saved, so actual historical updates
are NOT reconstructed. Reports: runs/probes/gradient_{B,trainfit,holdout}_v1.json. No immediate weighting
fix justified. The known unused pure-correlation path still omits row weights; it is not the MSE plateau.

`scripts/layer_probe.py`: frozen baseline, chain-grouped four-fold fitting, sampled rows with inverse
inclusion weights, final epoch only; ridge/shrinkage selected inside fit data, never on B. Controls:
h2 head refit, h1+h2 bypass, input-projection+h2 bypass, equal-width h2+h2^2 nonlinear head. Full B/holdout
baseline reproduces 0.682362434 / 0.670761995. Fit on 1024 train sequences: B gains all within -0.00010
and +0.000012, train holdout gains within +/-0.000031. Fit on all A: B gains +0.000332 / +0.000420 /
+0.000564 / +0.000525, every chain-bootstrap interval crosses zero; train holdout worsens -0.000769 /
-0.001029 / -0.000888 / -0.000692. Excluding B chains linked to A shrinks gains further. No variant meets
the predeclared +0.002 B / +0.001 versus h2 / holdout >= -0.0005 gate. Do not deploy any of these heads.
This rejects these frozen readouts, not all end-to-end representations. Reports and coefficients:
runs/probes/layer_{train,A}_v1.{json,npz}. Next discriminator: state/innovation interventions before a
selective structural redesign; independent architecture audit still pending at this checkpoint.

New diagnostic tests: 22 pass; full suite 409 pass, two existing warnings. Measurements use CUDA,
~2.8-3.3 GB peak allocation, two CPU threads and blade-testlock. No production code or schedule change.

## Independent-instrument memory trial (2026-10-28, pre-registered)

Implementation `16d19a1`; protocol and advancement criteria in DIAGNOSIS.md. Move from cheap frozen
readout/weight probes to a controlled architecture trial. Keep a row-clock GRU112x2, plus two private
48-unit instrument GRUs fed their own 52 raw inputs and 52 differences before shared compression.
Readout sees the main state, both private states and their elementwise interaction. Event variant
updates each private memory on any own-instrument change; row variant updates them every row. Both
initialize on the first row; the main core always updates, so forecasts are never held between events.
This differs from the old i0-price-clocked branch on an already-mixed first GRU.

`gru112_inst48_{event,row}_la16_s0`: identical 215,890-parameter models and initialization, differing only
in clock; six-epoch LA16 alpha1, original |y|*(P3+.05) loss, batch128/chunk1000, lr.002, seed0. Reference
is gru128_la16a1_e6, with unchanged disabled-flag behavior. Each launcher automatically evaluates its
final checkpoint on full B and the 400-sequence train holdout. No best-epoch selection.

Advancement: standalone OR an A-selected blend with gru128_ens6_e6 (weights {0,.25,.5,.75,1}) must reach
B >= 0.68436 and holdout >= base-0.0005, with neither target materially worse. Then seed1 and A fine-tune;
otherwise no production advancement (see the separate research criterion below). A clock mechanism
requires replicated event-vs-row evidence. CPU export is
explicitly blocked until a matching runtime/parity/throughput test, or distill a better causal teacher.

429 full-suite tests pass, two existing warnings; 20 new architecture tests. Real-data chunk smoke has
finite gradients and ~2.57 GB peak allocation. Median CUDA step: row .0306s, event .0769s, reference .0197s;
not CPU scorer measurements. Runner tools/run_instrument.sh refuses old run directories; benchmark
artifact runs/probes/instrument_step_v1.json. Launches use separate user-systemd units with 20 GB host
and 40% VRAM limits, blade-testlock, and two CPU compute threads. Cancellation requested for the old
pending read-only architecture audit; no unreturned report was used. Existing submission plan unchanged.
Launched both seed-0 runs by 17:07 UTC in connectome-inst48-{event,row}-s0 user services; both reached
training batches. GPU ~149 W / 2542 MHz, total use ~10 GB. Final evaluation is part of each launcher;
no score result or promotion is claimed while the runs are still in progress.

Independent assessment completed through OpenCode Go / Gemini 4 Argon. No active functional bug found;
event-vs-row isolates the clock, but either versus GRU128 also changes width, routing and interaction.
Before inspecting training scores, DIAGNOSIS.md added a SECONDARY research criterion: >=+0.002 B versus
the matched LA16 reference, positive paired chain-bootstrap lower bound, and matched holdout >=-0.0005
may earn one ENS6-target follow-up. The original 0.68436 production-oriented gate is unchanged; gains
from stronger teachers and different architecture are not assumed additive.

Measured the review's trigger-frequency concern on 64 B and 64 train-holdout sequences, seed20261028,
all post-warm-up rows: runs/probes/instrument_event_rates_v1.json. B any-column update rates i0/i1 are
91.55%/54.31%; within class3, 95.20%/17.69% (train-holdout class3: 94.44%/18.52%). Price-only B rates are
29.74%/12.66% overall and 32.89%/7.19% in class3. Thus the i0 clock is dense, but hard-class i1 memory
is held on most rows. Aggregate rate alone cannot prove equivalent dynamics. Longest sampled B quiet
spans: i0 272 rows, i1 1213. This is mechanism relevance, not an accuracy gain. No mid-run trigger change.
Dropout is zero in both runs; core-only dropout scope is a future-policy question, not a present bug.

Row-clock control completed successfully: **B 0.68106 / train holdout 0.66934**, runtime 11m44s,
peak host memory reported by systemd as 12.9G. It is only +0.00017 B versus the matched LA16 reference, so does not qualify
standalone. The event-clock result and predeclared blend comparison then completed as follows.

Final outcome: event model **B 0.68107 / train holdout 0.66986**, runtime 21m09s. Independent FP32
moments reproduce row/event B 0.68105760 / 0.68106646; event-minus-row +0.00000886, chain-bootstrap
95% [-0.000636, +0.000850]. Both are only about +0.00017 versus matched LA16, with intervals crossing
zero: neither passes the secondary research criterion. Mean within-class3 B: matched LA16 0.42802,
ENS6 student 0.42881, row 0.42710, event 0.42621; the hard class gets worse.

A selects 25% candidate + 75% ENS6 student for both: row blend B 0.68246972 (+0.00010728, CI
[-0.00013469, +0.00030296]); event blend 0.68246739 (+0.00010495, CI [-0.00003888, +0.00024603]).
Excluding A-linked B chains leaves +0.000111/+0.000120. Predictions correlate ~0.9966 with ENS6 and
0.9979 with each other. Both miss 0.68436. Blend holdout is skipped because B fails; individual
holdout did run. Report/moments: runs/probes/instrument_blends_s0.{json,npz}. Stop this architecture
trial: no second seed, ENS6-target follow-up, fine-tune, export implementation or public submission.

Follow-up `scripts/state_intervention.py` (bfd2ac4) holds both GRU states on current transition types
while always updating real feature history; controls use A-only fixed random hold rates, not future
per-sequence counts. 64 A sequences select the unmodified baseline. On 256 B sequences, suppressing
i1-only / i0-volume-trade-without-price / i0-price updates changes WP -0.001907 / -0.084308 / -0.024855;
random controls -0.001684 / -0.036504 / -0.008564 at broadly similar B rates. Every nonempty hold also
hurts 256 train-holdout sequences, though rate matching is less close across periods. There are zero
all-112-inputs-unchanged rows in the sampled data, so the all-quiet intervention has no coverage.
These are hierarchical row buckets and all state updates are held; other inputs may change on those
rows too. This locates sensitive transitions, not isolated feature causation or a causal prediction
ceiling. It rejects treating non-price updates as disposable noise, not all alternative encoders.

B subset baseline 0.698346 is NOT a full-B improvement (sample composition); compare paired changes
only. Artifact runs/probes/state_intervention_v1.{json,npz}, 42.7s evaluation, A-selected screen fails.
17 new tests; full suite 446 passed, two existing warnings. Initial suite found TF32 test-order
sensitivity; test now matches the CLI's explicit FP32 settings, with no relaxed tolerances. No
candidate provides a reliable improvement. Next unresolved direction: exact joint-lattice/target or
nonlinear input representation, not another clock-frequency sweep.

### Exact-lattice auxiliary trial (2026-10-28, pre-registered before any B evaluation)

Support audit first (scripts/lattice_audit.py, runs/probes/lattice_support_v1.json; train rows weighted by
P3, valid rows by the true mask). Every train and valid sequence is on its class lattice: max |Y/q - round|
2.0e-4 / 2.5e-4, no off-lattice sequence; the in-repo label-derived classes (connectome/mixup.py
lattice_classes) agree 100% with the external review's tick arrays, so the class arrays are reproducible
in-repo. Unclipped half-widths 15/8/4/3 cells for q 0.125/0.241/0.469/0.657 (3q = 1.971 < 2), plus one
terminal clip cell per side: 33/19/11/9 cells per target. Clip-cell share of metric weight is large in
class 0 (21% train, 19% valid) and small in class 3 (7% / 3.5%). The labels' joint structure is strong:
weighted mutual information between k0 and k1 is 0.83/0.96/1.05/1.20 nats (train; valid 0.87-1.30), and
in class 3 the weighted sum k0+k1 is -1 on 42-50% and -2 on 35% of the weight. This is marginal label
structure, an upper bound on what a joint head could encode, not a conditional gain.

Design. One training-only head per class on the final GRU features (connectome/lattice.py), labels only
(teacher targets are continuous). `--lattice-aux joint`: one softmax over all (k0, k1) cells.
`--lattice-aux independent`: the sum of two per-target softmaxes, i.e. the same pair log-likelihood under
a product model. Both use row weight mean(|clip y0|, |clip y1|) x (P3 + 0.05), so they differ ONLY in
factorization; zero labels carry no weight. Loss = the unchanged ENS6 distillation MSE + 0.3 x lattice CE.
The deployed predictor is untouched: eval outputs and the exported weights/engine are byte-identical to a
plain model (tests/test_lattice.py), and a plain fine-tune from a lattice base drops the heads.
Third arm: the existing 64-bin HL-Gauss label histogram auxiliary (weight 0.3, sigma 0.1), which gave
+0.00105 B on the LA16 recipe. It separates "exact joint structure" from "any label auxiliary".

Runs, seed 0, otherwise exactly the gru128_ens6_e6 command (GRU128 x2, 6 epochs, batch 128, lr 2e-3,
ENS6 alpha 1, P3 row weights): gru128_ens6_latj_s0, gru128_ens6_lati_s0, gru128_ens6_hl64_s0.
Reference seeds 0/1/2: B 0.68236 / 0.68202 / 0.68169 (mean 0.68202, range 0.00067); holdout seed 0 0.67076,
seeds 1-2 evaluated alongside. Predictions written now: joint and independent within -0.001..+0.0015 B of the
reference mean, joint minus independent within +-0.0007 (seed-noise size); hist64 about +0.0005.
Screen (per arm): B >= 0.68269 (reference mean + seed range), above the hist64 arm, and train holdout
>= reference holdout - 0.0005. Mechanism check for any arm that passes: class-3 within-class B WP and
weighted sign AUC on |y/q| >= 2 rows vs the reference; a gain without class-3 tail movement is labelled
calibration. Promotion: two more seeds of the passing arm; paired three-seed mean gain >= max(2 x range,
0.0015) before the ftall fine-tune, export, parity and a single public submission. Otherwise stop: no
seeds, fine-tune, export or submission. Ceiling expectation: +0.001-0.002 B at best. Even a pass does not
close the ~0.010 public gap to first place on its own.

Outcome (19:20 UTC): **no arm passes; stop.** Reference seeds 0/1/2 holdout 0.67076 / 0.67063 / 0.67101
(runs/probes/ens6_reference_holdout_v1.jsonl; mean 0.67080).
| run | B | train holdout | B vs ref mean | class-3 WP | class-3 tail sign AUC t0/t1 |
|---|---|---|---|---|---|
| gru128_ens6_e6 (ref seed 0) | 0.68236 | 0.67076 | +0.00034 | 0.42881 | 0.8005 / 0.7918 |
| gru128_ens6_latj_s0 (joint lattice) | 0.68168 | 0.66961 | -0.00034 | 0.42702 | 0.7994 / 0.7910 |
| gru128_ens6_lati_s0 (product control) | 0.68159 | 0.66939 | -0.00043 | 0.42686 | 0.7991 / 0.7902 |
| gru128_ens6_hl64_s0 (64-bin label histogram) | 0.68261 | 0.67027 | +0.00059 | 0.42859 | 0.8009 / 0.7920 |
Predictions held for joint-minus-independent (+0.00009) and the histogram arm; both lattice arms landed at
the low end of their range. Exact lattice supervision on train labels lowers class-3 WP and tail direction
and costs ~0.0012-0.0014 of train holdout: it fits train-label detail that does not generalize, and the joint
factorization adds nothing over the product model. The histogram arm misses the B bar by 0.00008 and loses
0.0005 holdout; with seed noise ~0.0003 it is not a reliable gain either. Per the preregistration: no seeds,
fine-tune, export or submission. Mechanism report runs/probes/lattice_mechanism_v1.json
(scripts/lattice_eval.py). Caveat on intervals: seed 1 vs seed 0 of the reference alone gets a chain-bootstrap
interval excluding zero (-0.00034 [-0.00061, -0.00007]); these intervals are conditional on the trained
models and understate seed variance, so they cannot certify small effects. Also, the auxiliary CE (~1 nat
x 0.3) dwarfs the distillation MSE (~0.002), so gradient clipping at 1.0 likely rescales trunk updates in all
three arms; a smaller auxiliary weight is untested, but the joint-vs-product comparison is unaffected.

Side measurement (tools/ensemble.py, runs/probes/ens6_seed_average_v1.log): averaging seeds of the ENS6
GRU128 student gains nothing. Singles B 0.68236 / 0.68202 / 0.68169; three-seed average 0.68226; pairs
0.68237 / 0.68221 / 0.68203 (each about the mean of its two members). Students of one reachable causal
teacher converge to the same function, so a same-recipe ensemble at inference would double scorer time
for no gain. Ensembles only helped when members approximate an unreachable (lookahead) target differently
(ENS6 itself: +0.002 over its members). Any inference-time ensemble needs genuinely different members.

### Can training weights use the future? Non-causal mask probe (2026-10-28)

Row weights only shape training, so they may use future inputs, and P(scored) weighting was the change that
transferred most to the leaderboard (3.5x). scripts/mask_window_probe.py fits LightGBM on the seven raw groups'
change indicators at offsets -8..+8 plus current a0-a7, with and without P3, on 100 valid-B sequences and
scores 100 disjoint B sequences (P3 was fitted on A, so it is out of sample on both). AUC on 1.99M rows:
P3 alone **0.9478**; event windows causal 0.8306, two-sided 0.8413; P3 + causal window 0.9461, P3 + future
window 0.9469, P3 + two-sided 0.9472. Future events add ~0.01 AUC to the window features alone and nothing on
top of P3: is_scored is not a function of the near future, so a lookahead mask model cannot sharpen the train
weights (consistent with the earlier shifted-input lookahead mask models, AUC 0.941/0.925). Lever closed.
Report runs/probes/mask_window_v1.json.

### Does GRU256 capacity survive the production fine-tune? (2026-10-28)

The only measured capacity gain is gru256_la16ens_e6 (B 0.68328, +0.0009 over the GRU128 ENS6 student), and
GRU256 does not fit the scorer budget with the current engine. Before any engine work: the identical valid-A
fine-tune that takes gru128_ens6_e6 to B 0.68376 / 0.68384 (seeds 0/1; 4 epochs, lr 3e-4, alpha 0.5, true
mask), applied to the GRU256 base. Prediction 0.6840-0.6855. Outcome, B by epoch / final train holdout:
| run | ep0 | ep1 | ep2 | ep3 (final) | holdout |
|---|---|---|---|---|---|
| ftA_gru256_la16ens_ENS6_a0.5_s0 | 0.68304 | 0.68436 | 0.68390 | **0.68378** | 0.67139 |
| ftA_gru256_la16ens_LA16ENS_a0.5_s0 | 0.68302 | 0.68447 | 0.68387 | **0.68369** | 0.67040 |
| ftA_ens6base_ENS6_a0.5_s0 (GRU128 reference) | 0.68231 | 0.68354 | 0.68369 | 0.68376 | 0.67097 |
Prediction missed: at the matched recipe the GRU256 pipeline equals GRU128. It peaks after one epoch then
overfits A; even its best epoch (chosen on B, so optimistic) is only +0.0006-0.0007. Capacity is not the
production bottleneck; a faster engine to deploy GRU256 is not justified on this evidence.

### Deep research round 4: causal signal screen (GPT-6.1 Sol, 2026-10-28)

Report and scripts (local only): /home/mysterious/storage/scratch/connectome-sol-r4/REPORT.md; receipts
runs/probes/sol4_*. Baseline is the cached ENS6 ensemble (B 0.682970, holdout 0.672312). **No candidate
warrants student training.**
1. Gap anatomy by target structure (Shapley swap of s = t0+t1 and d = t0-t1 between ENS6 and a teacher,
   diagnostic only): direction carries 94.2% of the LA16 gain on B (+0.0562 of +0.0597) and 98.0% of LA64's;
   class 3 the same (94.5% / 101%); train holdout 97-98%. Swapping in a teacher's sum alone loses (-0.0035
   LA16). The level problem is directional too (direction-level oracle +0.0319 B vs sum-level -0.0048). Quiet
   ("other") rows have the largest teacher gaps (ENS6 WP 0.399 there vs 0.821 on i0-price rows).
2. Exact discrete book-state memory (36 causal features: visit/entry counts, dwell age, revisit gap, past exit
   direction, extrema distances, state rank, novelty), as a residual LightGBM head on frozen ENS6 fitted on A
   with a 229-feature current-row control: B -0.00013 [-0.00097, +0.00062], holdout +0.00013.
3. Event-anchored i1, trade and a0-a7 changes since the last i0 price event (63 features): B -0.00033
   [-0.0025, +0.0015], holdout +0.00052. Combined with (2): B +0.00006, holdout -0.00010; class-3 changes all
   within noise; no head recovers sequence levels.
Feature cost would be small (~0.7 us/row for memory features), but there is nothing to deploy. Remaining
representation research should target causal direction/innovation information for class 3; no sum/cost
calibrator, state-memory or event-anchor student is justified.

### Deep research round 4: strategy, transfer and CPU budget (GPT-6 Astra, 2026-10-29)

Report (local only): /home/mysterious/storage/scratch/connectome-astra-r4/REPORT.md; receipts in the same folder
and runs/astra4_teacher_20261029. **No measured route to top three**; one new small measured gain.
1. Existing models already beat ENS6 as a teacher. Blend chosen on valid A over a 0.25 simplex grid:
   **ENS6R = 0.5 ENS6 + 0.25 gru256_la16ens_e6 + 0.25 gru256_la16_e6**, B **0.683754** vs ENS6 0.682970
   (+0.00078, chain 95% [+0.00024, +0.00157]; unlinked B +0.00091). Rechecked here from the saved moments:
   identical numbers, and a finer 1/8 grid on A picks nearly the same blend (B 0.683756). The A gain is only
   +0.00031, so the B figure is the optimistic end. The GRU128 ENS6 student kept ~70% of ENS6's gain over LA16,
   so the expected student gain is ~+0.0002-0.0005 before the valid fine-tune shrinks it.
2. Local-to-public transfer, seven train-only rows: public = 1.100 x all-valid - 0.0968 (r 0.957; offset range
   0.0271-0.0308). Valid fine-tuning transferred at 1.7-2.4x its A->B analog; readouts at -0.03x.
3. CPU (tools/bench.py, P-core 4, loaded machine, random weights except the anchors): GRU128 x2 anchor 18.0-18.3
   us/row (scorer 24m51s); one-layer GRU256 / projection 128 **23.3 us/row, ~32-37 scorer min**; one-layer
   GRU224 / projection 96 16.9 us/row (~25 min); two GRU96 x2 24.8 us/row (~34-37 min); two-layer GRU256 fp32
   72.5 (bf16 60.1) us/row, over budget. The int8/bf16 engine paths compress storage only and still multiply in
   fp32; native VNNI/BF16 kernels would be a separate project with zero value until a bigger model wins.
4. Team merge (deadline 2026-11-01): for two equal-quality models, gaining +0.003 needs weighted prediction
   correlation <= 0.982 and +0.010 needs <= 0.941; our own students and teachers correlate 0.995-0.999.
   Only a lawful merge with a genuinely different model has a plausible +0.005-0.010 upside. Lead's decision.
5. Selection: use public to reject regressions, not to tune; three matched seeds per recipe change; stop new
   hypotheses after 2026-11-10; the Predictorium shake-up (3rd public -> 12th private) argues for robust picks.

Official team rules (wundernn.io/connectome/docs/rules and /timeline, read 2026-10-29 through the MultiLLM
gateway): teams of up to 5; create, join or merge until **2026-11-01 23:59 UTC**, then never; joining is final
(no leaving or kicking). On a merge everyone moves into the team whose invite link was opened, which keeps its
name and leader. Merge budget: all members' submissions so far, failed ones included, must not exceed 5 x days
since the 2026-09-11 start (255 by Nov 1); ours is ~22. One shared 5-per-day limit, one leaderboard entry, the
leader alone picks the final submissions ("some" previously scored ones, re-scored on a separate hidden Final
Dataset), prizes split equally. **"Private sharing between participants is also not allowed"**, so complementarity
cannot be measured before a merge: before deciding, only public scores and general ideas can be compared, and
the prediction-correlation check comes after the irreversible join.

Inference inputs (starter pack utils.py, the official step-by-step scorer): each DataPoint carries only seq_ix,
step_in_seq, need_prediction and the 112 features; need_prediction is the warm-up flag (step >= 99, checked by
validate_sequence), and is_scored is used only by the scorer. The scored mask is therefore never an inference
input, so it can only enter through training weights (P3) and the true-mask valid fine-tune. The data overview
also forbids carrying state across sequences or using seq_ix ("Sequences are independent: do not join them or
carry state across them"; seq_ix is shuffled), which closes cross-sequence test-time adaptation by rule.

Mask robustness (official FAQ: the test mask is hidden, "aim for reliable predictions at all required moments",
and check other moments to reduce "the risk of weaker results on the private final test"). WP on all valid
rows after warm-up, train-only models: unweighted gru128_diff 0.50814; P3 gamma 1 (gru128_rw1) 0.50769;
gamma 2 (gru128_rw2) **0.49576**; gru128_la16a1_e6 0.51690; gru128_ens6_e6 0.51917. Gamma-1 mask weighting cost
0.0005 on all rows while gaining +0.005 public, so the public mask resembles the valid one; gamma 2 cost 0.012
on all rows and lost 0.0011 public. The production recipe is gamma 1 and has the best all-rows score of the
train-only models, so it is not over-specialized. Rule for final selection: no pick may trade all-rows WP for
mask WP the way gamma 2 did.

Does is_scored depend on the targets? (2026-10-29) Training weights may use labels, so a label-aware mask model
would change the effective training target if the mask selected by y. LightGBM on 120 valid-B sequences, scored on
120 disjoint ones (P3 is out of sample on B): P3 alone AUC 0.9433; P3 + |y| 0.9429, + y 0.9428, + (y == 0)
0.9432. Within P3 bands the scored rate is flat in |y| (0.0274 vs 0.0307 for max|y| > 1 below P3 0.2; 0.869 vs
0.857 above 0.8), and no row has both targets zero. The mask is independent of the targets given P3, so
label-aware weights add nothing. Closed (inline check; numbers from the 2026-10-29 session log).

Route 2 test, pre-registered before any result (runs/ens6r_pipe; teacher files data/*/G256P.npy, ENS6R.npy):
three reference six-epoch GRU128 students of ENS6R (seeds 0-2, `gru128_ens6r_e6{,_s1,_s2}`) paired with
gru128_ens6_e6{,_s1,_s2} (B 0.68236 / 0.68202 / 0.68169), plus the valid-A fine-tune analog of each base
(ENS6R alpha 0.5, `ftA_ens6r*`) paired with the ENS6 recipe's (`ftA_ens6base_ENS6_a0.5_s0` and the new
controls `ftA_ens6base_s{1,2}_ENS6_a0.5_s0`). Prediction: base +0.0003 to +0.0006,
after fine-tune +0.0001 to +0.0004. Promote to a public probe (tools/ship.sh with TEACHER=ENS6R) only if the
three-seed mean paired gain is >= +0.0003 both before and after the fine-tune, at least two of three pairs are
positive at each stage, and mean train holdout does not drop by more than 0.0005. Otherwise drop it. This is an
additive candidate below the 0.0015 recipe-replacement bar, not a route to the gap.
Outcome (2026-10-29): the written teacher reproduces the blend (valid ENS6R B 0.683754; the GRU256 pair alone,
G256P, 0.683428). Final-epoch B, ENS6 -> ENS6R recipe, seeds 0 / 1 / 2:
| stage | seed 0 | seed 1 | seed 2 | mean paired gain |
|---|---|---|---|---|
| base student | 0.68236 -> 0.68228 | 0.68202 -> 0.68205 | 0.68169 -> 0.68194 | **+0.00007** |
| valid-A fine-tune | 0.68376 -> 0.68348 | 0.68299 -> 0.68299 | 0.68299 -> 0.68313 | **-0.00005** |
Gate failed at both stages; prediction missed: the GRU128 keeps ~10% of the +0.0008 teacher gain instead of
~70%. The gain comes from the two GRU256 members, whose extra function a GRU128 student apparently cannot copy.
Dropped: no ship, no submission.
Together with the 25-student Caruana result, the teacher headroom a GRU128 can absorb is used up; a wider teacher
portfolio (route 4) needs members the student can copy, which the existing pool does not supply. Teacher files
data/*/{G256P,ENS6R}.npy deleted after this record; runs/ens6r_pipe/teacher.sh rebuilds them in ~30 min.

### Weight interpolation and extrapolation along the valid fine-tune (2026-10-29)

Valid fine-tuning is the biggest public mover after P(scored) weighting (1.7-2.4x its local analog), so the
question was whether the fine-tune stops short (extrapolate, lam > 1) or overshoots (WiSE-FT style, lam < 1).
scripts/ft_interp_probe.py scores base + lam x (ft - base) for gru128_ens6_e6 and its two valid-A fine-tunes
(ftA_ens6base_ENS6_a0.5_s{0,1}); lam 1 reproduces their logged B exactly. Report runs/probes/ft_interp_v1.json.
| lam | 0 | 0.5 | 0.75 | 1 | 1.25 | 1.5 | 2 |
|---|---|---|---|---|---|---|---|
| B, seed 0 / 1 | 0.68236 | 0.68352 / 0.68353 | 0.68375 / 0.68380 | **0.68376 / 0.68384** | 0.68349 / 0.68362 | 0.68304 / 0.68316 | 0.68108 / 0.68088 |
| train holdout | 0.67076 | 0.67130 / 0.67119 | 0.67121 / 0.67108 | 0.67097 / 0.67087 | 0.67048 / 0.67041 | 0.66977 / 0.66983 | 0.66673 / 0.66672 |
B peaks at the fine-tuned weights; extrapolation loses on B and on the train holdout (-0.0003 B at 1.25). lam 0.75
keeps B (-0.00003) and gains +0.0002 train holdout, but the train period is the wrong direction for the test
(fine-tune gains grow on public), so production stays at lam 1. Lever closed.

### Deployable capacity and diversity screen (2026-10-29, pre-registered before any result)

Every shape here fits the scorer budget by Astra's timings; none had been trained. runs/capacity_pipe/arm.sh: the
gru128_ens6_e6 recipe (six epochs, seed 0) with another GRU shape and teacher, then the matched valid-A fine-tune
analog (alpha 0.5, 4 epochs, lr 3e-4, true mask). Arms (name: teacher, hidden / projection / layers, fine-tune
teacher; projected scorer minutes):
- `g256l1_la16ens_e6`: LA16ENS, 256 / 128 / 1, ENS6; 32-37 min. LA16ENS is the teacher where width helped
  (two-layer GRU256 0.68328 vs GRU128 0.68167 before the fine-tune).
- `g256l1_ens6_e6`: ENS6, 256 / 128 / 1, ENS6; 32-37 min.
- `g224l1_ens6_e6`: ENS6, 224 / 96 / 1, ENS6; ~25 min.
- `g96x2_ens6_e6` and `g96x2_la16ens_e6`: 96 / 96 / 2 each, fine-tuned with their own teachers, scored as a fixed
  50/50 pair (no weights fitted on A, which the fine-tune has seen); 34-37 min for the pair.
Reference: the production pipeline at the same stage, ftA_ens6base_ENS6_a0.5_s0, B **0.68376** (base seeds 1 / 2:
0.68299 / 0.68299). Gate: an arm (or the pair) earns seeds 1-2 and then an export, timing and public probe only if
its fine-tuned B >= **0.68476** (+0.001). Prediction: every arm within +-0.0007 of 0.68376, since the
fine-tune already equalized the two-layer GRU256.
Outcome, final-epoch B (base / after the valid-A fine-tune):
| arm | base | fine-tuned | vs 0.68376 |
|---|---|---|---|
| g256l1_la16ens_e6 (GRU128 on LA16ENS: 0.68167) | 0.68166 | 0.68251 | -0.00125 |
| g256l1_ens6_e6 (GRU128 on ENS6: 0.68236) | 0.68216 | 0.68349 | -0.00027 |
| g224l1_ens6_e6 | 0.68200 | 0.68351 | -0.00025 |
| g96x2_ens6_e6 | 0.68142 | 0.68273 | -0.00103 |
| g96x2_la16ens_e6 | 0.68095 | 0.68231 | -0.00145 |
| GRU96 pair, fixed 50/50 (scripts/pair_eval.py) | | 0.68308 | -0.00068, chain 95% [-0.0016, +0.0000] |
Every arm fails the gate, and none beats the GRU128 even before the fine-tune. One layer of 256 does not reproduce
the two-layer GRU256's width gain on LA16ENS (0.68166 vs 0.68328), so that gain needs depth and width together,
which costs ~107 scorer minutes. The two GRU96 students, trained on different teachers, still correlate 0.9967
(each 0.996-0.998 with the GRU128), so a deployable pair has nothing to average. Report
runs/probes/pair_g96x2_v1.json. Closed: no deployable shape or pair beats the production GRU128, so
faster kernels, low rank and int8/BF16 engines have nothing to deploy.

## Prior art (checked 2026-10-27)

- Prophet (facebook/prophet): additive trend + Fourier seasonality + holidays, fit per series offline with Stan.
  Not applicable: no calendar seasonality (no position effect measured), 20k-row tick sequences, anonymized
  quantile-normalized inputs, and per-row causal inference at ~50 us/row.
- Wunder Predictorium (2026, same t0/t1 targets and weighted Pearson, 32-feature book, 1000-row sequences):
  public write-ups use causal GRUs on raw features plus lags/rolling means, |y|-weighted MSE (beat Huber and a
  batch-correlation loss), seed/size ensembles with per-target blends. Finalists report strong distribution
  shift between splits and a large shake-up in the private re-scoring. Correction, October 30: the author
  reports public third at one point, fifth at the finish and private twelfth, and retrospectively regrets
  omitting train + valid; that is an untested explanation, not a private-test ablation. SWA "helped a bit"
  for a self-reported 74th place, with no quantitative ablation or ensemble recipe disclosed.
- Wunder RNN Challenge (2025, next-state R^2): correction, October 30: a post-competition GRU portfolio's
  development CV resembles top leaderboard numbers but does not establish a winning hidden-test score.
  The official runner-up reports transformers; the seventh-place author describes a Transformer/LSTM/TCN
  hybrid (GALAM). Neither discloses a reproducible winning recipe. insuperabilehart won the competition.
- Jane Street Real-Time Market Data Forecasting (2024-25) second place (Patrick Yam; the winner was ms
  capital, corrected 2026-10-27): GRU-based axial transformer, global
  normalization, multitask auxiliary targets, loss = metric, fixed-epoch seed averaging, online learning
  (not available here: no labels at test time).
- LOBCAST benchmark (Prata et al. 2024): 15 deep LOB models all drop sharply on new periods; robustness to
  shift matters more than architecture.
- Implications for us: period shift deserves explicit tests (train vs valid sequences separate with AUC
  0.979 on per-sequence summaries, scripts/period_weights.py). Compare train-only and train + valid models
  rather than assuming the latter must win; seed soups of fine-tunes from one base cost nothing at inference
  (tools/soup.py). See RESEARCH.md for the extended source list and untried directions.

## Large models and fine-tuned LLMs, 2026-10-31 UTC (finished; pre-registered)

Question: does size, or LLM pretraining, reach first-place level (train-only B >= 0.692)? Protocol, gates,
predictions and results: `RESEARCH_20261031_SCALE_LLM.md`; in context: `RESEARCH_20261031_METHOD_AUDIT.md`.
- Arm A: tfS (causal attention, 11.6M parameters, four epochs on all 204M fitting rows, LA16ENS target) ends at
  B **0.68047**, train holdout P3 0.66991, below GRU256 (0.68328); the gate fails (Result 2), though B still
  rose in the fourth epoch. Six more GRU256 epochs overfit: B 0.68328 -> 0.68071 (Result 1).
- Arm B: Gemini 3.5 Flash-Lite tuned on 35,000 text rows scores 0.180 against ENS6 0.635 on the 2,021 B rows it
  answered; ridge on the same numeric inputs scores 0.609. The gate fails; the text route is closed.
- Never ran: tfL (218.7M), tfM (~53M) and arm C (Gemma 4 E2B with LoRA). Google Cloud refused GPU quota, also
  after the paid upgrade, and the Kaggle T4 worker cannot hold the bf16 full-data package
  (`RESEARCH_20261031_CLOUD_MIGRATION.md`; recipes `plans/vertex_scale.plan`, `plans/kaggle_scale.plan`). The
  "scale ruled out" verdict needs tfL, about 4.2 hours per epoch on the local GPU.

Discord, 31 Oct (read-only; `runs/discord_recon_20261031/notes.md`): top-24 at 02:29 UTC led by
G_alzi-Research 0.6758 (about 7 submissions; "bitter lesson", "never used their gru", no EMAs or hand
features), Mech_Korolya_Artura 0.6747, Order_of_the_Orb 0.6745 (delegates decisions to Opus/Sol), Gargantua
0.6742 (apparent ZaytsevIlya + vostankovich merge). Organisers: the split is a plain time split (train, valid,
public test, gap, private test); ensembles and distillation are explicitly allowed; public write-ups are not
permitted even after the end; runtime varies, about one run in seven is 10-30% slower.

## Outside audit and its architecture designs, 2026-10-31 UTC (four pre-registered nulls)

The user's commissioned GPT Pro audit (48-record ledger, code fixes, and three untrained architecture designs)
was checked on our data and its designs trained here; code vendored in `audit/gptpro_20261031/`.
- Defects (`RESEARCH_20261031_AUDIT_CHECKS.md`): the residual double clip, the ENS6 clip-order mismatch and the
  write-only TCN context bug are real in code but negligible or absent in our caches (under 0.4% of metric
  weight; ENS6 B changes by 2.5e-7; the LA16 cache matches its saved-context replay exactly). The other confirmed
  defects are in deployment tools (parity checks that pass NaN or exit 0 on failure). The audit's
  target-structure screen finds no formula among 50 fixed families.
- Architecture (`RESEARCH_20261031_ARCH_MEMORY.md`), each against a matched control, B on the true mask:
  matrix-memory branch beside GRU128 after the A fine-tune, UNSIGNED -0.00011 and SIGNED -0.00009 vs BASE
  0.68411; the same branch on the LA16ENS target +0.00001 / +0.00002 vs 0.68161; a third GRU layer 0.68195 vs
  0.68236; the event-anchored latent filter +0.00012 vs the frozen base, and 0.00010 below its row-clock control.
  All four gates (+0.0010) fail. The audit's evaluator reproduces our incumbent exactly (B 0.68236).
- Not run: the raw-event ring (projected 48-53 scorer minutes, too close to the 60-minute limit) and the
  low-rank transition reserve.
- The one positive: the plain continuation (six more epochs of the production GRU128 on 0.5 ENS6 + 0.5 label at
  lr 3e-4, then the usual A fine-tune) beats the incumbent with the same fine-tune by B +0.00035 / +0.00135 /
  +0.00136 on seeds 0-2 (mean +0.00102; A-unlinked +0.00102; train holdout P3 +0.00146). Its pre-registered gate
  (mean +0.0005, all seeds positive) passes; prediction was +0.0002. Same GRU128, so scorer time is unchanged.
  tfS as a seventh ENS6 member adds +0.00003 (GRU256 +0.00045), so a longer tfS is closed.
- Follow-up (pre-registered): 12 epochs instead of 6 is worse on every seed (B -0.00151 vs 6 epochs, -0.00049 vs the
  incumbent), and a teacher-only 6 epochs adds +0.00014, so the label half carries the gain and length beyond 6 is
  closed; label-only 6 epochs is no better than the mix (B -0.00015 vs mixed, +0.00087 vs the incumbent), so the
  mixed stage stays the proposal. Its 2-epoch cousin scored nothing on public (`gru128_ens6_trlab_ftall`, 0.66405). Built, parity-checked,
  not submitted: `submissions/gru128_ens6_cont6_ftall_s{0,1,2}.zip` (hashes in `RESEARCH_20261031_ARCH_MEMORY.md`).
  They are in no submission plan; the scheduled checks must not upload them. Spending slots on them is the user's call.
- Tooling bug found: `connectome.data.Prefetcher` (`reuse=True`) leaks pinned batch buffers, about 1.7 GB per epoch per
  process, so long runs fill memory. Mechanism not yet pinned down. Not fixed yet.

## Submission plan, 2026-10-30 UTC (no qualified upload)

At 00:31 UTC, the page confirms **0/5 today**, 23 total, zero active, rank
**86/5584**, best **0.66442**. All 23 prior scores and durations are unchanged.
The UTC reset completed; no new score needs adding to the public table.
Receipt: `runs/submission_checks/20261030_0031_r16_no_upload.json`.

The fixed 50/50 ENS6-seed-2 + LA16 production pair passes FP32 parity (maximum
error 1.30e-6), packing and one-core runtime feasibility: 46.94 minutes projected,
51.63 with 10% stress, 1.24 GiB peak process RSS. It is not eligible to submit:
its A-only analog scores B **0.683489**, below the stronger single **0.683760**.
Gain versus the matched seed-2 single is +0.000432 (chain CI +0.000029 to
+0.000845), but the train-holdout change is -0.000321, below the -0.000300 floor.
Both predeclared failures stand; do not tune blend weights or resubmit this pair.

**Upload queue: empty.** The runtime pass demonstrates available capacity; it
does not qualify a failed accuracy screen. Keep today's slots available for a
new qualified candidate. No first-place result has been achieved. Protocol and
results: `RESEARCH_20261030_CPU_BUDGET.md`, `RESEARCH_20261030_CPU_BUDGET_RESULTS.md`.
Completed-competition evidence: `RESEARCH_20261030_PRIOR_COMPETITIONS.md`.

Scheduled check, 2026-10-30 00:44 UTC: reloaded the submission page for
alikestocodes. All 23 file/score/time records match the public table and the
00:31 receipt; no newly finished result or changed decision. Rank 86/5584,
best 0.66442, **0/5 today**, **zero active**. The latest upload queue is empty,
so nothing was submitted. Receipt:
`runs/submission_checks/20261030_0044_scheduled_check.json`.

Scheduled check, 2026-10-30 00:50 UTC: all 23 submission statuses, scores and
durations remain unchanged. Rank 86/5584, best 0.66442, **0/5 today**, **zero
active**. No new result or changed plan decision; the upload queue remains
empty, so nothing was submitted. Receipt:
`runs/submission_checks/20261030_0050_scheduled_check.json`.

Scheduled check, 2026-10-30 01:40 UTC: all 23 submission statuses, scores and
durations still match the public table and the previous check. Rank 86/5584,
best 0.66442, **0/5 today**, **zero active**. No new result or changed decision;
the latest upload queue is empty, so nothing was submitted. Receipt:
`runs/submission_checks/20261030_0140_scheduled_check.json`.

Scheduled check, 2026-10-31 00:08 UTC (00:05 run): the submission page for
alikestocodes shows **0/5 today**, **zero active**, 23 total, rank **87/5613** and
best **0.66442**. All 21 scored submissions and two terminal timeouts match the
leaderboard table, including every scoring duration. No newly finished score
needs adding and no pre-registered submission decision changed. The latest upload
queue remains empty, so **nothing was submitted**; all five slots remain available.
Receipt: `runs/submission_checks/20261031_0008_scheduled_check.json`.

Scheduled check, 2026-10-31 00:50 UTC: freshly loaded submission-page records for
alikestocodes match all 23 logged filenames, outcomes, scores and durations.
Rank **87/5613**, best **0.66442**, **0/5 today**, **zero active**. No new result
needs recording or changes a pre-registered decision. The latest upload queue is
still empty, so **nothing was submitted**. Receipt:
`runs/submission_checks/20261031_0050_scheduled_check.json`.

Scheduled check, 2026-10-31 01:41 UTC (01:40 run): the refreshed page for
alikestocodes confirms **0/5 today**, **zero active**, rank **87/5613**, best
**0.66442**. All 23 submissions' outcomes, scores and scoring durations match the
leaderboard table and the 00:50 receipt. No new result changes the plan's decision;
the upload queue is still empty, so **nothing was submitted**. Receipt:
`runs/submission_checks/20261031_0141_scheduled_check.json`.

Experiment outcome, 2026-10-30 05:17 UTC: the fixed joint recurrent-attention
screen completed all three seed-0 fits and one held-out evaluation. P3 research
holdout scores: attention **0.674985**, current-state branch **0.675364**,
ordinary GRU **0.674501**. Attention gains of -0.000379 and +0.000484 both miss
the required +0.000500; target 1 declines against both controls. The
teacher-unlinked gain versus current-state is -0.000843 and also fails.
Independent reconstruction confirms the decision; the ordinary checkpoint
exactly reproduces the previous control. Runtime passes at 33m21.5s projected,
36m41.7s stressed, but accuracy fails. Park this fixed design, with no
confirmation seeds, reserved-cohort or B evaluation, control promotion or
upload. **Upload queue remains empty.** No public score changed in this
experiment, and the site was not rechecked. Protocol and complete results:
`RESEARCH_20261030_LOCAL_ATTENTION.md`,
`RESEARCH_20261030_LOCAL_ATTENTION_RESULTS.md`.

Experiment outcome, 2026-10-30 (pre-registered, `RESEARCH_20261030_RESIDUAL.md`): can a causal network
predict a lookahead teacher's advantage over ENS6? A GRU128 trained on clip(T) - clip(ENS6) correlates with
the true residual on B at only **0.045 / 0.028** (LA16) and **0.017 / 0.013** (LA64), about 0.01 on quiet
class-3 rows. ENS6 + R loses 0.0002-0.0003 B and 0.0001-0.0002 holdout; beta chosen on A gives 0.
Gate fails for both arms. The reachable part of the teacher signal is already in ENS6, so reachability-gated
or stronger privileged distillation has nothing left to transfer to this model family. Close the branch.

Literature check, 2026-10-30: three agents read all 1,396 Hugging Face papers from October 2026
(architectures, training, time series), and two deep-research reports covered frontier LLM blocks and
competition/microstructure ideas. None gives a measured path to +0.005. The ranked microstructure ideas are
already tested here: i1 traces since the last i0 event (B -0.00033), cross-instrument signed area, queue-flow
features, target/lattice forensics, and causally routed tick-class specialists (B +0.00057). The one
transferable architecture result is arXiv 2606.12364: at 1-40M parameters on time series, xLSTM [3:1] beats
Mamba-2 and Gated DeltaNet, and a delta rule allowed negative eigenvalues (beta in (0, 2)) nearly closes the
gap. The large hybrid run (`RESEARCH_20261030_HYBRID.md`) tests the same question with Gated DeltaNet. The
only untested cheap lead the paper agents agree on is a training-only joint future-input auxiliary,
expected ~0.

Experiment outcome, 2026-10-30 (pre-registered, `RESEARCH_20261030_MUON.md`): Muon (torch, RMS matched to
AdamW) on the GRU128 student's hidden matrices, learning rates 1e-3 / 2e-3 / 4e-3, gives B 0.68200 /
0.68268 / 0.68220 against AdamW 0.68236, train holdout +0.0006..+0.0010 in every arm. The holdout-chosen
4e-3 arm is -0.00016 B; the gate fails. Muon learns faster early but ends at the same function. No SOAP or
SoftServe follow-up.

Experiment outcome, 2026-10-30 (pre-registered, `RESEARCH_20261030_INPUT_AUX.md`): a training-only head on
the top GRU state predicting future input-window changes (16/64/256 rows, all 112 channels), trained jointly
with ENS6 distillation, gives B 0.68187 / 0.68138 at weights 0.003 / 0.03 against 0.68236, holdout -0.0002 /
-0.0005. The gate fails and the cost grows with the weight. Close the future-input auxiliary family (Looking
Ahead, JEPA, PathFM variants) for this student.

Experiment outcome, 2026-10-30 (pre-registered, `RESEARCH_20261030_HYBRID.md`): a 7.0M-parameter causal
hybrid of 2025-2026 LLM blocks (gated short convolutions, Gated DeltaNet, 256-row sliding-window attention,
SwiGLU, sandwich norm; `--rnn hybrid`) trained on LA16ENS scores B 0.68217 / train holdout 0.66910, against
GRU256 0.68328 / 0.67061 and GRU128 0.68167 / 0.67074. It fits the teacher better than GRU256 (train loss
0.2528 vs 0.2613) and generalizes worse. Architecture does not raise the causal ceiling; stop architecture
work.

Third deep-research report, 2026-10-30 (ChatGPT conversation 6ae441b9, written from the technical report):
its first-ranked step is the residual reachability diagnostic, already run above (correlation 0.01-0.05),
which by its own rule ends its second step, reachability-gated distillation (arXiv 2607.27055). Its third,
next-i0-event hazard/sign/size outputs fed back as recurrent inputs, is a linear readout of a state the GRU
already carries, trained by the event supervision that cost B in proportion to its weight (Sol round 3).
Its fourth, warm-up-conditioned event priors, overlaps the causal class router and specialists (+0.00057).
Its selection advice matches ours: rank finals on B, train holdout, class-3 and quiet-row correlation and
seed spread, treat sub-0.001 B gains as provisional, and choose final-family diversity by error correlation.

Behaviour audit, 2026-10-30 (`RESEARCH_20261030_BEHAVIOUR.md`, diagnostic only): over 253 cached students
the equal-weight average is exactly mean quality x diversity; the 166 train-only members correlate 0.983, so
their average (0.68184) sits above the mean member and below the best (0.68328), and honest ensemble selection
gains +0.001-0.002. Calibrated on A, the students' B errors are 98.6% shared: 79.5% of the metric weight is on
rows that at least 95% of them get right, 11.6% on rows at most 5% get right; class 3 has 49% of the weight
and 68% of the shared error. The 22-column i0 change at the next i0 event lifts the calibrated consensus from
0.682 to 0.840 (0.737 alone); event timing or the next 16 rows of i0 or i1 add at most +0.002, the realized
sequence level +0.030. Per-sequence routing chosen on the first half loses 0.031. GRU128, GRU256 and the 7M
hybrid share one class profile (class 3 at 0.43, 21% tail sign errors).

Experiment outcome, 2026-10-30 (pre-registered, `RESEARCH_20261030_HARD_EXAMPLES.md`): fine-tuning
gru128_ens6_e6 for 2 epochs on its hardest blocks (500-row blocks ranked within class by out-of-fold student
error) scores B 0.68076 / train holdout 0.66694 with soft hardness weights and 0.67605 / 0.66103 on the
hardest quarter alone, against the P3 control 0.68322 / 0.67264; the gate fails. The hardest quarter of
unseen B improves (+0.010 correlation, +0.006 after A recalibration, sign error 28.28% -> 28.20%) while the
three easier quarters lose twice the score. Closed for this student.

Score-gap audit, 2026-10-30 17:30 UTC: sampled parquet/array alignment, the trained
ENS6 export and metric checks pass. True-label predictions score 1; CPU/FP32
maximum prediction difference is 5.36e-6. The normal control reproduces B
0.683220861. Class 3 carries 48.88% of metric weight and 67.90% of affine
residual error. Shared ensemble errors and future-event oracles do not establish
an irreducible-noise fraction or a universal causal ceiling; the earlier reports
now qualify those claims. The 200 R17 reserved sequences are inside the repeatedly
evaluated standard 400 holdout and are not historically untouched.

The fixed input-only hard-specialist gate, fitted on 822 chain-purged A sequences,
scores B 0.683426823: gain +0.000205963, chain 95% [-0.000086531, +0.000514966].
It loses 0.000692734 on the 200 previously screened train-holdout sequences
(reserved IDs excluded). Both constant-blend coefficients fitted on A are zero.
The +0.001/positive-bound/holdout gates fail; park this gate without a sweep or
upload. Independent reconstruction agrees. **Upload queue remains empty** and
first place remains unachieved. Protocol and findings:
`RESEARCH_20261030_SCORE_GAP.md`, `RESEARCH_20261030_SCORE_GAP_RESULTS.md`.

Experiment outcome, 2026-10-31 (pre-registered, `RESEARCH_20261031_SCALE_LLM.md`, arm B): Gemini 3.5
Flash-Lite tuned on 35,000 text rows scores 0.180 (mean of 8 samples) against ENS6 0.635 on the 2,021 of 5,000 B
rows it answered; the base model 0.100 against 0.695. Ridge on the same numeric inputs scores 0.609. Gate fails;
the LLM text route is closed. The large causal transformers and the Gemma backbone have not run (no GPU on the
trial cloud project, Kaggle T4 too small); tfS reached B 0.67827 after two of four local epochs.

### Input tails screen (2026-10-31): closed

Up to 49 of the 224 standardized inputs have excess kurtosis above 100, and values reach 240 standard deviations
(`runs/input_tails_20261031`). Bounding them with asinh before the input layer (`--in-squash asinh`, GRU128
LA16ENS recipe, seed 0) gives B 0.68136 vs 0.68167 for an exact-reproduction control, train holdout +0.0005:
the pre-registered gate (+0.0010 B and both holdouts up) fails. `RESEARCH_20261031_INPUT_SQUASH.md`.
Training is deterministic for a fixed seed: the control matched `gru128_la16ens_e6` after every epoch.

## Submission plan, 2026-10-29 UTC (one LA16 backup probe)

Allocate one discretionary public probe before the UTC reset. This releases one
previously reserved slot; it does not promote any failed local experiment or
change the three-matched-seed replacement requirement. The daily quota resets at
00:00 UTC independently of whether all five slots are used.

At 23:21 UTC the account is 86/5583, best 0.66442, 2/5 today, 22 total, none
scoring. All 22 prior results match the public table; no new score needs adding.
Submit only `gru128_la16e6_ftall.zip`, the existing unsubmitted no-readout backup
from the October 28 plan. It directly distills LA16, then uses four all-valid
fine-tune epochs. Its A-only analog has B 0.68262; the production valid score
0.70270 is in-sample. This is an exploratory transfer measurement, not a locally
qualified replacement for ENS6.

Archive: 856,247 bytes, SHA256
614d7850678bf42593c8132080f79d71bb8e7d26a2f9b4800d4b3d9aa1ff4195.
ZIP CRC and all four file comparisons with the existing export directory pass.
Fresh float32 parity on two complete valid sequences passes at max error
1.967e-6 (tolerance 1e-4); the earlier unpacked smoke check also passed.
Single GRU128x2, unchanged CPU engine, no future input: previous local measurement
23.40 us/row and planned scorer budget 27-33 minutes, below the 40-minute ceiling.

Pre-submission prediction: public 0.660-0.665, speculative. Decision: record the
result, with no automatic second upload. A score at least 0.6650 warrants a
separate matched-replication proposal; below that, park this backup. Any production
recipe replacement still needs at least +0.0015 paired mean over three matched
seeds. Follow this one submission to a terminal result and record its scoring time.
Preflight receipt: `runs/submission_checks/20261029_2321_la16_before.json`.

Submitted at 23:24 UTC: `gru128_la16e6_ftall.zip`, ID `1xzkyda3`. The page
confirms successful upload, 3/5 today and 23 total; no score yet. One submission
is active. Do not upload it again. The displayed local timestamp has a date
rollover inconsistency; use the observed UTC time in the receipt:
`runs/submission_checks/20261029_2324_la16_submitted.json`.

Outcome, verified after reload at 23:50 UTC: **0.66382**, **24m32s**, 714 MB.
The score is inside the pre-registered 0.660-0.665 prediction, but 0.00118 below
the 0.6650 replication threshold and 0.00060 below the existing best 0.66442.
Park this backup; no automatic replicate or further upload. All 22 older results
are unchanged. The account remains 86/5583, **3/5 today**, 23 total, **zero active**.
One slot was used and completed. The next quota reset is October 30 at 00:00 UTC
(05:30 IST), regardless of the two unused slots. First place remains unachieved.
Receipt: `runs/submission_checks/20261029_2350_la16_finished.json`.

## Submission plan, 2026-10-28/29 UTC (public seed noise)

Purpose: measure how much the public score moves by seed alone for the current best recipe, so later paired
public comparisons have a noise gate (Sol round 3, section 5). Same architecture and engine as
gru128_ens6_ftall (24m51s on the scorer). Both packed as submissions/<name>.zip, float32 parity PASS
(tools/parity32.py, max error 1.19e-6 / 1.62e-6), unpacked smoke PASS, 856 KB.
Local (all-valid fine-tunes, so B is in-sample): base B 0.68236 / 0.68202 / 0.68169 for seeds 0/1/2;
fine-tune B 0.69379 / 0.69451 / 0.69458; train holdout 0.67062 / 0.67165 / 0.67185.
1. `gru128_ens6_ftall_s1` (seed 1 base and fine-tune): submitted with the last 2026-10-28 slot.
2. `gru128_ens6_ftall_s2` (seed 2): first slot of 2026-10-29.
Prediction: each within 0.66404 +- 0.0015. Outcome: seed 1 scored 0.66403 (25m16s), 0.00001 below seed 0, although its
train holdout is +0.001 higher: holdout differences of that size do not show up on public.
3. `gru128_ens6_trlab_ftall` (second slot of 2026-10-29): gru128_ens6_e6 -> 2-epoch train-only fine-tune on
   0.5 ENS6 + 0.5 labels (event_control_s0) -> the usual all-valid fine-tune. Float32 parity PASS (max error
   1.94e-6), smoke PASS, 856 KB, same engine and cost as gru128_ens6_ftall. Local: train holdout 0.67139 vs
   0.67062 for gru128_ens6_ftall (in-sample B 0.69629 vs 0.69379); the A analog ftA_trlab_s0 is B 0.68404 vs
   0.68376. Prediction 0.6638-0.6652. Decision: >= 0.6650 earns a seed-1 replicate before it replaces the
   recipe; below that the train-label stage is dropped. Decision: the range over seeds 0-2 is the public noise for
single-seed comparisons; a later recipe change needs a paired mean gain of at least twice that range (and at
least 0.0015) over three seeds before it replaces this recipe. Further 2026-10-29 slots stay empty unless
a newer plan section adds candidates.

Check, 2026-10-29 04:45 UTC: all 20 previous submissions match the leaderboard table (18 scores,
two timeouts); no newly finished result. The account started at 0/5 today with none still scoring.
Submitted the two remaining planned singles in order, both parity PASS above and about 25 min alone-time:

| Submitted (UTC) | Submission | ID | B (in-sample) | Outcome |
|---|---|---|---|---|
| 2026-10-29 04:44 | gru128_ens6_ftall_s2 | 03xzr6om | 0.69458 | 0.66442, 25m41s; within prediction |
| 2026-10-29 04:44 | gru128_ens6_trlab_ftall | 2d64l9z2 | 0.69629 | 0.66405, 25m41s; within prediction, below advancement gate |

Reload confirmed both entries, 2/5 today and 22 total. Seed 2's prediction interval is 0.66254-0.66554;
the three-seed public range remains pending. The train-label prediction (0.6638-0.6652) and >= 0.6650
replication decision also remain pending. Leave the remaining three slots empty under this plan.
Receipt: `runs/submission_checks/20261029_0444_utc.json` (page text and uploaded zip hashes).

Protocol correction, 2026-10-29 05:02 UTC, before either new score was available: the saved final-stage
metadata differs beyond seed. Seed 0 uses `warmup_frac=0.10`; seeds 1/2 and the train-label candidate use
0.03. The A analogs have the same difference: `ftA_ens6base_ENS6_a0.5_s0` uses 0.10, while
`ftA_trlab_s0` uses 0.03. Architecture and feature-normalization buffers match, and the other active
fine-tune recipe arguments match. Thus the three public scores measure recipe-plus-seed variability,
not pure seed noise, and the train-label probe does not isolate the label stage. The shorter ramp raises
summed learning rate by about 7.75% at the same update count; this is a potential confound, not a measured
cause of a score change. The prediction intervals and >= 0.6650 advancement threshold remain unchanged.
Any replacement comparison must use matched schedules as well as matched seeds; retain the minimum
0.0015 paired mean gain over three seeds.

After both official scores, run the missing seed-0 A control `ftA_ens6base_ENS6_w003_s0`: same
`gru128_ens6_e6/last.pt` initializer and four-epoch A fine-tune, changing only warmup from 0.10 to 0.03.
Compare its final checkpoint with the existing control and `ftA_trlab_s0` using the same FP32 evaluator:
masked B, all-row B, per-target scores, train holdout, and B with known A-chain links removed. This
separates ramp effect from initializer effect; it does not itself qualify another submission. No
additional public slot is allocated until the two official results and local evidence have been reviewed.

Outcome, 2026-10-29 05:13 UTC: both singles finished in 25m41s. Seed 2 scored **0.66442**, inside
0.66254-0.66554 and +0.00038 above the previous best. The live leaderboard now shows **81/5564**
(previously 92), with third at 0.67387 and a remaining gap of 0.00945. The three recorded base-recipe
scores span 0.00039 (0.66403-0.66442); seeds 1/2 share the same warmup and also span 0.00039.
This small sample does not establish a population noise bound. Twice the observed range is 0.00078,
so the pre-registered minimum paired mean replacement gain remains 0.0015 over three matched seeds.

The train-label candidate scored **0.66405**, inside 0.6638-0.6652 but 0.00095 below its fixed
0.6650 advancement gate. Drop the train-label stage; do not spend a slot on its replicate. Its local
B gain did not earn public advancement, and the warmup confound prevents attributing its score to
labels alone. No additional submission: 2/5 used, zero scoring, three reserved. The next local work is
the missing warmup control and the fixed causal-scale test in `RESEARCH_20261029_PUBLIC_FOLLOWUP.md`.
Only a new qualified submission plan can release another slot.
Receipt: `runs/submission_checks/20261029_0513_utc.json` (official page text, rank and decision).

Local follow-up: the missing warmup-0.03 A control completed 1,120 updates. Common FP32 masked B is
0.683755 versus 0.683760 at warmup 0.10 (gain -0.0000054, chain CI [-0.0000756, +0.0000590]);
train holdout is 0.670977 versus 0.670974. Train-label versus this matched control is +0.0002834 B,
with chain CI [-0.0002457, +0.0007613]. No warmup promotion or reversal of the failed train-label
public gate. Full cohort evidence: `runs/r9_public_followup/warmup_robustness.json`.

Causal-scale follow-up: both matched A fine-tunes completed. Ordinary / unscaled / normalized masked B
are 0.683760 / 0.683758 / 0.683803. The normalized branch gains only +0.0000431 versus ordinary
(chain CI [-0.0001660, +0.0002667]) and +0.0000450 versus its equal-size feature control; unlinked B
is +0.0001081. The fixed 0.002 / 0.001 / 0.001 improvement gates fail. Close this branch/fine-tune
test: no replication, horizon sweep, export implementation or public submission. Full results and
verification are in `RESEARCH_20261029_PUBLIC_FOLLOWUP.md`; gate receipt:
`runs/r9_public_followup/causal_scale_gate.json`. Source checks: 760 tests passed, two existing warnings.
Final check at 05:43 UTC: 2/5 today, zero scoring, rank 81/5564, best 0.66442. Three slots remain reserved;
no additional upload. Top three is still unachieved. Receipt: `runs/submission_checks/20261029_0543_utc.json`.

Next local screen, pre-registered before execution: first-99-row prefix summaries interacting with
frozen h2, compared with additive, within-class shuffled-context and equal-width hidden-product
controls on two chain-disjoint fitting-data pairs. The archive has no direct test of this mechanism,
but class routing and earlier
additive summaries already failed. The exact cohort, PCA, ridge, metric and advancement rules are
in `RESEARCH_20261029_PUBLIC_FOLLOWUP.md`. No A/B or train-holdout scoring, recurrent training,
export or public submission is authorized by a positive fitting-data screen alone. Three slots stay
reserved; this is not a new submission candidate.

Fixed-prefix outcome: both fitting-data evaluation cohorts fail. Interaction versus frozen base is
-0.000550 / -0.001224; it loses to additive and within-class shuffled context, while its gains over
hidden-product controls remain below +0.001 with intervals crossing zero. Both target-0 loss gates
also fail. Park this exact prefix-summary/readout proposal: no recurrent training, dimension/prefix
sweep, export or submission. Receipt: `runs/r9_public_followup/prefix_context_screen.json`; full
protocol, results and verification: `RESEARCH_20261029_PUBLIC_FOLLOWUP.md`. Full suite at 16abcfb:
788 passed; the later CUDA-device default fix passes 32 focused checks and the actual GPU screen.

Final check, 2026-10-29 06:31 UTC: rank **81/5565**, best **0.66442**, third **0.67387**
(gap 0.00945). Both new scores are unchanged, 2/5 today, 22 total, zero scoring. No further upload;
all three remaining slots are reserved because no tested follow-up qualifies. The top-three goal
is not achieved. Receipt: `runs/submission_checks/20261029_0631_utc.json`.

Signed-area follow-up, 2026-10-29 07:09 UTC: the separately pre-registered 64-transition
cross-instrument area screen failed on both new fitting-train evaluation cohorts. Gains versus
the frozen base are **-0.0011434 / -0.0004743**, below the fixed +0.002 gate; all four control
gain and confidence-interval gates fail as well. This is a fitting-data diagnostic, not a public
or B score. Park this fixed representation; no recurrent training, window/projection sweep,
export or submission follows. Details and provenance: `RESEARCH_20261029_AREA_RESULTS.md`.
No additional public upload was made. The remaining three October 29 slots stay reserved;
the top-three objective remains unachieved. The last official account check is still 06:31 UTC.

First-place checkpoint, 2026-10-29 around 10:01 UTC: objective raised to **verified first
place**. The live account is **83/5572**, best **0.66442**, first **0.67450** (gap **0.01008**).
Today's two scores and 25m41s scoring times are unchanged; **2/5 today**, none still scoring.
No additional upload; three slots stay reserved. The previous failed screen does not close
the objective. See `RESEARCH_20261029_FIRST.md` for the current investigation and rule check.

Label-half replacement outcome, 2026-10-29: the six pre-registered fine-tunes finished.
Mean paired masked-B gain is +0.0001799, below +0.0007, with one negative pair and a
shared-chain 95% interval [-0.0007520, +0.0011121]. All pairs lose on all-row B and on
P3-weighted train holdout (losses 0.0008181-0.0011270, beyond the 0.0005 limit).
The mechanism fails stage one. Do not run the conditional reverse fold, all-valid
fine-tune, export or public test; do not sweep horizons or weights from these results.
The 0.6650 public gate remains untested. No new upload, three slots reserved, first
place unachieved. Details: `RESEARCH_20261029_LABEL_HALF_RESULTS.md`.

Account refresh, 2026-10-29 11:01 UTC: **84/5574**, best **0.66442**, first **0.67450**.
Still **2/5 today**, no scores pending and no newly finished result. No upload made.
The public leaderboard table is unchanged; the remaining three slots stay reserved.
Receipt: `runs/r11_first_place/standing_20261029_1101_utc.json`.

Event-clock diagnostic, 2026-10-29, pre-registered before new scores: compare the
existing matched four-epoch LA32 and LA64 students on the fixed, research-exposed
400 training holdout sequences. Require a useful dense-versus-17-64-row tradeoff,
including a within-class-3 check, before training any event-clock teacher. Correct
inclusive boundaries and sequence-end censoring first. No new B look, training,
export or upload is authorized by a diagnostic result alone. Three slots remain
reserved. Frozen protocol: `RESEARCH_20261029_EVENT_DIAGNOSTIC.md`.

Outcome, 2026-10-29 11:52 UTC: the matched student diagnostic fails one required
gate. LA64-minus-LA32 is -0.0011416 on dense rows and +0.0018059 in the 17-64 bucket,
but the latter's 95% interval [-0.0005737,+0.0043880] includes zero. The pooled
contrast (+0.0029475) and within-class-3 contrast (+0.0044902) have positive lower
bounds; they do not override the missing benefit gate. No event teacher training,
alternate bucket or B rescue, export or submission follows. Independent 10,000-draw
reconstruction agrees within 1.9e-15; 32 focused tests and Ruff pass. Three slots
remain reserved, first place unachieved. Full result and limits:
`RESEARCH_20261029_EVENT_DIAGNOSTIC_RESULTS.md`.

Pretraining and augmentation audit, 2026-10-29: the submitted model starts from
competition-trained weights, with no external pretrained model. Distillation has
a positive matched local comparison; affine jitter, density dropping with online
teacher targets, and same-class mixup produced no qualified gain. Dedicated
self-supervised input pretraining remains a hypothesis, with compute controls and
group-disjoint fitting required before testing. Pure ENS6 imitation would retain
the same teacher target. See `RESEARCH_20261029_PRETRAINING_AUGMENTATION.md`.
The full suite at `337f895` passed 924 tests in 208.13s (two warnings), recorded in
`runs/r11_first_place/main_preflight_tests.log`. No new candidate or submission;
the three reserved slots and existing decision rules stay unchanged.

Staged input pretraining, 2026-10-29: the fixed seed-zero comparison is complete.
Two input-only epochs predict future input-window changes 56.2% better than persistence,
but four subsequent label epochs give P3-weighted screening WP **0.66812229**, versus
**0.66924248** for four label epochs and **0.67062615** for two plus four label epochs.
Differences -0.00112019 / -0.00250387 fail both +0.001 gates and per-target conditions.
All-row differences are positive (+0.00201811 / +0.00105204), which does not rescue
the failed primary conditions. Shared-chain intervals include zero; this rejects the
fixed recipe, not all self-supervision. The 200-sequence reserved cohort and B remain
unopened, no confirmation seeds or export follow, and no submission slot is used.
Five stages took 13m24s on the 5090. Full suite: **1,076 passed**, two existing warnings.
Protocol/result: `RESEARCH_20261029_INPUT_PRETRAINING.md` and
`RESEARCH_20261029_INPUT_PRETRAINING_RESULTS.md`; receipts: `runs/r12_input_pretraining/`.

Learned error-feedback memory, 2026-10-29: the fixed rank-eight, 512-row adapter
passes local CPU feasibility after an equivalent block-projection optimization
(DELTA +0.57017 us/row / 3.824%; MEMORY +0.93851 us/row / 5.954%). Four 96-update
fits then fail both evaluation cohorts: DELTA minus BASE P3 is -0.01092810 and
-0.00528930, with both shared-chain 95% intervals below zero; all-row differences
are -0.01948111/-0.01181499. DELTA beats MEMORY by +0.01167547/+0.01289398, but the
control is weaker still. All fixed base-relative conditions fail. No model sweep,
full-training continuation, B evaluation, export or submission follows. R12's
screening/reserved data and all validation remain unused by this experiment.
Full suite: 1,221 passed, two existing warnings; independent scores/intervals agree
within 8.1e-16. Protocol/results: `RESEARCH_20261029_FAST_MEMORY{,_RESULTS}.md`;
receipts: `runs/r13_fast_memory/`. The first-place objective remains unachieved.
First place remains unachieved and the three public slots remain reserved.

Learned-boundary normalization, 2026-10-29 16:09 UTC: three matched six-epoch,
9,360-update LA16 fits completed. LAYER minus BASE P3 is +0.00038789, versus
AFFINE +0.00044780; both miss the frozen +0.0005 condition and both shared-chain
95% intervals include zero. Per-target, all-row and teacher-unlinked guards pass;
the unlinked gains +0.00109737/+0.00083256 cannot rescue the primary failure.
CPU feasibility passes at +0.09995 us/row / +0.607% for LAYER, parity 3.58e-7.
This is insufficient positive local evidence, not a public score or a proof of
universal normalization failure. No confirmation seeds, reserved evaluation,
B evaluation, production export or submission follows. Full suite: 1,355 passed,
two existing warnings; independent moments/intervals agree within 2.22e-16.
Details: `RESEARCH_20261029_BOUNDARY_NORM_RESULTS.md`. Continue solo research;
no team discovery or contact. No slot used, first place unachieved, and the last
official account check remains 11:01 UTC.

Chunk-order interleaving, 2026-10-29 18:50 UTC: the fixed seed-zero screen passes
at +0.00116506 / +0.00104434 P3 versus ordinary / refreshed blocked training.
All six conditional confirmation fits then completed. On the reserved cohort,
three-seed mean gains are -0.00004376 / -0.00007755; shared-chain 95% intervals
[-0.00068009, +0.00060553] / [-0.00073054, +0.00062560] include zero and both
miss the fixed +0.001 gate. Every-seed, target, all-row, teacher-unlinked and
positive-lower-bound conditions also fail against both controls. The screening
pass does not qualify this model. Park the fixed recipe; no sweep, B evaluation,
production fine-tune, export or submission follows. Nine fits took 104m20s on
the 5090. Full suite: 1,489 passed, two existing warnings; independent confirmation
reconstruction agrees within 2.22e-16. The first 0.30-memory pilot failed before
real-data training; the pre-fit 0.40 resource amendment passed without changing
the model or accuracy gates. The ordinary control reproduces the previous
six-epoch baseline bitwise. Details: `RESEARCH_20261029_CHUNK_ORDER_RESULTS.md`.
No public score or slot changed in this experiment. The last official account
check remains October 29 at 11:01 UTC; first place remains unachieved.

## Submission plan, 2026-10-28 UTC

Singles only, at most two scoring at once. Slots 1-2 stay unchanged. All candidates below are packed as
submissions/<name>.zip and parity PASS. Old readout candidates: max error 8.4e-4 against float16 cached
references. New LA16 candidates: max error 9.8e-6 against float32 references; unpacked smoke PASS; <0.9 MB.
No lookahead teacher is included in any submission.
1. `lstm128_kd12_ftall_ro`: today's best public model (lstm128_kd12_ftall, 0.66004) plus the conditional
   readout fit on all valid (lstm128_kd12 residuals). Same backbone, so slot 1 - 0.66004 measures the head's
   leaderboard effect. Local evidence: +0.0015 on B for A-fine-tuned models. Hypothesis 0.6615-0.6640. ~38 min.
2. `lstm128_kd12_ftall_e8_ro` (same time as slot 1): 8-epoch all-valid fine-tune (lr 2e-4) plus the same
   head. A analog: B 0.68076 (previous best LSTM). Slot 2 - slot 1 measures stronger adaptation. ~38 min.
3. `gru128_kd12_ftall_ro`: GRU fine-tuned on all valid plus its own head (gru128_kd12 residuals). ~27 min.
   Submit only if slot 1 >= 0.6610. This is the old-GRU control for slot 5.
**Revision 2026-10-27 ~20:00 UTC (before any slot-4/5 submission): slots 4-5 now use the ENS6-distilled
student**, a strict local improvement on the LA16 student at identical architecture and CPU cost. Same
GRU128 x2 config as the LA16 candidates; float32 torch parity (tools/parity32.py, valid sequences 0-1, all
20k rows) max error 1.28e-6 / 1.10e-6 / 1.07e-6; unpacked smoke PASS; 856-863 KB. The LA16 versions below
remain packed, parity PASS backups (gru128_la16e6, gru128_la16e6_ftall, gru128_la16e6_ftall_ro).
4. `gru128_ens6e6`: train-only GRU128 distilled from ENS6 (the A-selected six-student ensemble of LA16-family
   students), six epochs, NO readout or valid fine-tune. All-valid 0.68938 / B 0.68236 (LA16 student
   0.68797 / 0.68089). Tests whether the distillation family transfers without period calibration.
   Hypothesis 0.659-0.664 (rough all-valid - 0.028 offset; uncertain); ~27-33 min budget.
5. `gru128_ens6_ftall_ro` if slot 1 >= 0.6610; otherwise `gru128_ens6_ftall` WITHOUT the readout.
   Four-epoch all-valid fine-tune (ENS6 teacher, alpha 0.5, lr 3e-4) of slot 4's model, with optional
   all-valid base readout. A -> B evidence: 0.68376 without / 0.68487 with head (LA16 pipeline 0.68262 /
   0.68417; old T12 GRU 0.67941 / 0.68101). With-head hypothesis 0.664-0.669, without-head 0.662-0.667;
   speculative, not a local-to-public conversion. Main comparisons: slot 5 vs slot 4 for calibration, and
   vs slot 3 for the new pipeline if available. ~27-33 min budget.
Decision rule once slots 1-2 score:
- slot 1 >= 0.6610: evidence for head transfer; submit slot 3, then 4-5 as capacity frees.
- slot 1 < 0.6610: skip slot 3 and the new readout, but still test the independently supported train-only
  student (slot 4) and its no-head fine-tune (slot 5). This replaces the earlier stop-all rule because the
  new distillation mechanism has since passed local testing. Skipping slot 3 does not block slots 4-5.
- slot 2 >= slot 1 + 0.001: stronger valid adaptation merits a later probe, not an assumption of monotonic
  improvement. A LSTM analog peaks near 8 epochs (with head: 8 ep 0.68076, 12 ep 0.68024, 16 ep 0.67898).
- Treat ~0.001 public differences as inconclusive given previous seed variation. Do not claim first-place
  performance from the new model's in-sample all-valid score 0.70461. No submissions remain on October 27.
Log: 00:05 UTC check: 0/5 used, nothing scoring, all earlier scores already recorded. Submitted slot 1
`lstm128_kd12_ftall_ro` (1EYOBCTI, 00:05 UTC) and slot 2 `lstm128_kd12_ftall_e8_ro` (0PNTXMXH, 00:06 UTC);
both scoring (2/5 today). Slots 3-5 wait for their scores and the decision rule.
Outcome (00:50 UTC check): slot 1 0.65999 (37m51s), below the 0.6615-0.6640 prediction and -0.00005 vs
lstm128_kd12_ftall (0.66004): the readout head does NOT transfer to the leaderboard (local +0.0015 on B was
period calibration that did not carry over, or is within noise). Slot 2 0.66001 (37m36s): +0.00002 vs slot 1,
below the +0.001 threshold, so longer valid adaptation does not help either. The head also costs ~2.3 min of
scorer time. Rule "slot 1 < 0.6610": skip slot 3 and every readout; submitted slot 4 `gru128_ens6e6`
(1P3BPVKQ, 00:50 UTC) and slot 5 WITHOUT the head, `gru128_ens6_ftall` (2DL2AEHK, 00:51 UTC); 4/5 used.
Slot 4 vs lstm128_kd12 (0.65671) tests distillation-family transfer; slot 5 vs slot 4 tests valid fine-tuning
on the new student (+0.0033 for the LSTM on 2026-10-27).
Outcome (01:40 UTC check): slot 4 `gru128_ens6e6` **0.66162** (24m31s), inside the 0.659-0.664 hypothesis and
+0.00491 vs lstm128_kd12 (0.65671) for +0.00412 all-valid: the distillation family transfers at ~1.2x, and
all-valid - public stays at 0.0278 (train-only offsets 0.0271-0.0293 since 2026-10-25). Slot 5 `gru128_ens6_ftall`
**0.66404** (24m51s), inside the no-head 0.662-0.667 hypothesis: valid fine-tuning adds +0.00242 on this student
(LSTM +0.0033). New best, public rank 88/5534 (1st 0.67434, 10th 0.67106, 50th 0.66620). A GRU128 also scores
~11 min faster than the LSTM. One submission left today; no planned candidate remains, so none is used.

## Submission plan, 2026-10-27 UTC

Singles only, at most two scoring at once. All exports pass tools/parity.py (max diff 4.9e-4).
1. `lstm128_kd12`: LSTM128 student of T12, train only (B 0.67771). The clean baseline. Prediction 0.6555-0.6570.
2. `lstm128_kd12_ftall`: slot 1's model fine-tuned on ALL valid (alpha 0.5, lr 3e-4, 4 epochs). Same base, so
   slot 2 - slot 1 measures how valid-period fine-tuning transfers to test. Half A -> B gave +0.0014-0.0017.
   Prediction: >= +0.002 means test is close to the valid period (then push period adaptation harder);
   +-0.001 means it is not (then stop fine-tuning work and focus on robustness).
3. `gru128_kd12fin_y_ft` (GRU, ~25 min): train with T12 targets + all valid with true labels, then fine-tuned
   on all valid. The half-A analog scored B 0.67983.
4-5. Ready backups (exported, parity PASS): `lstm128_kd12fin_y_ft` (LSTM version of slot 3), `gru128_kd12_ftall`
   (GRU of slot 2's recipe). Also ready: `gru128_kd12fin_y_s1_ft` (seed replicate of slot 3, measures leaderboard
   noise) and `gru128_kd12fin_y_e3_ft` (3-epoch base); both parity PASS, train-holdout 0.4547 / 0.4539. Choose after slots 1-3 score:
   - slot 2 >= slot 1 + 0.002: valid-period labels transfer; submit the seed replicate to size noise, then push
     adaptation (more valid weight, LSTM version).
   - otherwise: test period differs from valid; keep train-only students and stop fine-tuning work.
Outcome (00:56 UTC): slot 1 0.65671 (inside the 0.6555-0.6570 prediction), slot 2 0.66004: +0.00333, above
the +0.002 threshold. Valid-period fine-tuning transferred in this comparison at ~2.2x its local gain
(+0.0015 on B); this does not by itself establish the test period's distance from train or valid.
Rank 369 -> 209/5506. Following the rule: slot 4 = seed
replicate `gru128_kd12fin_y_s1_ft` (21NASGEA, 00:56 UTC) alongside slot 3 (2P20QHYP, 00:51 UTC); slot 5 =
`lstm128_kd12fin_y_ft` (LSTM version of slot 3) once one of them finishes. Next: push period adaptation
further (more valid weight, longer fine-tune, ensembles of fine-tuned students that fit 40 min).
Slots 3-4 (01:40 UTC): gru128_kd12fin_y_ft 0.65858 and its seed replicate 0.65972. Leaderboard seed noise
~0.001 for one recipe. The GRU stack (mean 0.6592) does not beat the LSTM fine-tune (0.66004) despite the
better half-A analog (0.67983); the LSTM base transfers better. Slot 5 = `lstm128_kd12fin_y_ft` (0W2Z7IGN,
01:40 UTC), the LSTM version of slot 3.
Three scheduled tasks ("Connectome submissions", 00:05, 00:50 and 01:40 UTC daily) wake this thread to log
scores and submit the next planned singles; each run follows the same steps, so a missed run is picked up.

## Submission plan, 2026-10-26 UTC

- A: `ens_gruP3_lstmPf` = gru128_rw1P3 + lstm128_rw1Pf (0.5/0.5), trained on train only. B 0.67814.
- B: `ens_fin_rw1` = gru128_fin_rw1 + lstm128_fin_rw1 (0.5/0.5): same recipe (gamma 1, Pfull
  weights on train) plus every valid sequence weighted by its true mask. No clean local score.
- A vs B measures whether valid data with true-mask weights helps on test. The half-A version
  (gru128_vAtm) was +0.001 on B.
- C: `gru128_rw2` single (gamma 2, B 0.67374) against gru128_rw1 (gamma 1, LB 0.65376): row weighting
  transferred 3.5x to the leaderboard, so test whether sharper weighting helps there despite B.
- D: `lstm128_kd10` single: LSTM128 distilled (alpha 1.0) from the 5-model average T5; matches the
  teacher on valid (0.68510) and B (0.67791). Tests whether a distilled student transfers to test.
- E (changed): `lstm128_kd12fin`, LSTM128 student of the 12-model average T12, trained on train +
  all valid (true-mask weights on valid, Pfull on train). B 0.67841, slightly optimistic.
- Order: singles first (C, D), pairs (A, B) only after one single scores, because the current
  engine build (connectome_engine.py md5 8cbf...) has not run on the scorer yet. E last.
- Predictions written before submitting (treat +-0.002 as noise, +0.004 as signal):
  A ~0.657, C ~0.653-0.655, D ~0.657, E 0.656-0.658 (>=0.6568 means mask quality transfers >1x),
  B open: >=0.660 means valid data with true-mask weights is a real lever, ~0.657 means it is not.
- All exports pass tools/parity.py (max |export - torch| 4.9e-4, the float16 cache precision).

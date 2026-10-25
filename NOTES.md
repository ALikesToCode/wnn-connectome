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

Takeaways:
- Row weighting by P(is_scored) moved the leaderboard 3.5x more than validation
  (+0.0052 vs +0.0015). The ensemble moved it about 0.7x its validation gain.
- Platform harness overhead is ~2m52s; GRU128 compute ~23 min; LSTM128 ~24.6 min.
  A GRU128 + LSTM128 pair fits the 60 min limit with ~9 min to spare.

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

# Drivers and analysis scripts for the 31 October architecture round

Copies of the scripts that produced the results in `RESEARCH_20261031_ARCH_MEMORY.md`, `RESEARCH_20261031_AUDIT_CHECKS.md`
and Addendum 2 of `RESEARCH_20261031_SCALE_LLM.md`. Their working copies, logs and outputs live in the gitignored
`runs/arch_v2_20261031/` (with `scripts/`), `runs/tfS_member_20261031/`, `runs/cont6_build_20261031/` and
`runs/audit_checks_20261031/`. They are kept as run, so a few early ones (`screen.sh`, `profile.sh`) point their
`PYTHONPATH` at a scratch extract of the audit package that has since been deleted; `audit/gptpro_20261031/probes`
holds the same code (`diff -r` identical). Run everything from the repository root.

| Script | Result |
|---|---|
| `profile.sh`, `screen.sh` | memory-branch cost profile and seed-0 screen (Result B) |
| `depth3.sh`, `depth3_confirm.sh` | three-layer GRU128 (Result A) |
| `arch_confirm.sh` | seeds 1-2 confirmation of the memory branch (never needed: the screen failed) |
| `blockL.sh`, `latent.sh` | memory branch on the LA16ENS target and the latent filter (Result C) |
| `cont_check.sh`, `inc2_retry.sh`, `after_cont.sh`, `cont_compare.py` | 6-epoch continuation on seeds 1-2 (Result D) |
| `member_blend.py` | tfS as a seventh ENS6 member (SCALE_LLM Addendum 2) |
| `length_check.sh`, `length_compare.py` | 12-epoch and teacher-only arms (Result E) |
| `direct_check.sh` | label-only arm (Result F) |
| `w003_check.sh` | Result D re-measured at the shipped warm-up 0.03 |
| `convert.py`, `build.sh` | conversion to the production format and the three built candidates |
| `clip_incidence.py` | residual clip incidence (F-21 in the audit checks) |

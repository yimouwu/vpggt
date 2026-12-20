# Verification record

## 2026-12-21 · Public checkout

- Base `187396e`. Ignored experiment files can remain in the Git index when they were added before an exclusion. A fresh-copy fixture and an index check both failed on the base.
- `31f482116c7f16d30085360520713cd94edb8cf4` extends exclusions and removes 19 tracking artifacts (129,030,499 bytes) from the index. All 19 working files and link targets were compared to their original blobs. Examples were unchanged. Existing Git history is intact.
- `python3 -B tests/test_public_tree.py` passed 2/2 checks. `git diff --cached --check` was clean. No model, evaluation metric or training data changed.

## 2026-12-21 · Camera-only replay

- `02990e5ceb4354ceaa56bea07f6ec2a6c2eb3b28` adds CPU analysis and tests. Identical physical window IDs occur with and without depth. Mixing those conditions answers a different question. The replay pins checkpoint, profile, protocol and support, and rejects duplicate windows.
- `python3 -B -m unittest discover -s tests -v` passed 9/9 locally. The 7 evidence tests passed under Python 3.10 on a second CPU. No training, weights or predictions changed.
- On the frozen v3.5 inputs, the four analysis entry points `analyze_partial_coverage_aau`, `reconstruct_allpair_from_aau`, `analyze_copy_prior_baseline` and `analyze_prior_dilution_before_after` (run as `python eval/<name>.py --out <tmp>`) matched 216, 24, 32 and 96 archived rows byte-for-byte. The largest discrepancy between the weighted and observed gaps was 3.6e-14 percentage points. This verifies an identity, with no causal interpretation.
- `python eval/bootstrap_prc_gap.py --seed 0 --n_boot 10000 --out <tmp>` matched support and all 48 point/interval triples to the archived four decimal places. Intervals condition on observed sequences, weights and training run. The before/after CSV uses output minus prior, the trajectory CSV uses prior minus output.
- `python eval/plot_per_iteration_curve.py --metric AUC30 --out <tmp>` and the same command with RTA5 reproduced both trajectory CSVs exactly. The labels in `plot_prior_dilution_all.py` were verified on both released and trained plots. The relabelled and default scores matched. Replaying the real-data checks requires the original experiment exports, which are excluded from version control.

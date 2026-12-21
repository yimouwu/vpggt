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

## 2026-12-21 · Fixed camera pairs

- `d7a8bd99669797bc7148132b29ab23d0289d69cf` compares fixed and moving pair sets. The same indices must remain provided or missing across masks to make a fixed-pair comparison.
- `python3 -B -m unittest discover -s tests -v` passed 14/14. On the original dev exports, `python3 -B eval/audit_prior_pairs.py --out <tmp>` checked 795 matched physical windows in 18 streams per domain, including the archived RGB-only and depth conditions. Across 976 aggregate AUC30 and directed AUC30 checks the largest error was 5.68e-14 percentage points (limit 1e-8). All 16 change decompositions passed. Two runs yielded byte-identical CSVs.
- This is descriptive post-processing on the original dev split. Fixed pairs, sequence breakdowns and RGB-only differences complement the original metrics. Neither checkpoint was retrained. No held-out test or independent training seed is implied.

## 2026-12-21 · Camera replay from cached predictions

- `b3648cc8de91a051f071147bba0d4a0ff97e18ac` verifies cached poses before running geometric output controls. All commands below ran on CPU in the original Python 3.10 evaluation environment. No checkpoint was loaded for inference.
- `python -B tests/check_cached_poses.py` passed 4/4. A synthetic nearly collinear trajectory tests sensitivity to the alignment method. The tiny random head checks the empty mask, iteration count and representation sensitivity. This test characterizes the existing head and says nothing about the frequency or effect size in a trained model.
- `python -B eval/cache_pose_subset.py --base outputs/final_tasks_20260926T154200 --out <new-pose-dir>` verified 390 prediction hashes, seven sequences and 65 matched windows. Recovered prediction and prior errors matched within 1e-5 degrees.
- `python -B eval/audit_cached_poses.py --base <new-pose-dir> --out <new-result-dir>` produced 12,740 window scores and 392 summaries. All 144 endpoint checks passed (maximum 2.84e-14 percentage points). Full-coverage fusion reuses the same observations. The partial controls operate on RGB predictions plus supplied prefix poses. These checks do not establish generalization, independence or a new model result.

## 2026-12-21 · Crossed geometric controls

- `b0301acd9cd3ec218319d0347cf542d465e17309` changes the rotation and scale estimators independently in the offline control. The positional fit, prefix and weight grid remain available as originally evaluated. No model paths were changed.
- `python -B tests/check_cached_poses.py` passed 5/5 on CPU. `python -B eval/audit_cached_poses.py --base <same-pose-dir> --out <new-dir>` passed 144 endpoint checks. Removing only the two new controls from the CSVs recovers the earlier 12,740 window, 1,372 sequence and 392 aggregate records exactly. Supplied-only and missing-only pair scores are unchanged across stitches.
- `python -B eval/verify_released_overlap.py --base outputs --out <new.csv>` checked all 390 window identities across the two sites and six released-weight streams. The workers use different hash formats. Both were reconstructed on the same inputs. Recomputed partial AUC30 and directed AUC30 matched 384 reference cells to within 5.69e-14 points, including 192 position-only stitch comparisons across archives within 1.43e-14 points. These checks apply to the released weights on these windows only.

## 2026-12-22 · Replay inputs and camera mask checks

- Code `6329715d10cd0d209801131dc2644b040e1ee374`. A prefix changes both the number of observations and which end of a relative pose is supplied. The new tests cover all 126 five-of-ten masks containing the reference view (21 AA, 35 AU, 35 UA and 35 UU for views 5 and 6), paired swaps, duplicate windows and invalid input metadata.
- `python3 -B -m unittest discover -s tests -v` passed 19/19 locally. The five new tests also passed under Python 3.10 on a second CPU. With the original private archives and data, `python -B eval/replay_inputs.py --out <private-cache> --workers 4 --smoke` passed 4/4. The same command without `--smoke` passed 795/795 across 80 sequences. Each original input digest matched, including depth used for evaluation. Replayed full-trajectory prior angular errors matched all 45 pairs per window within 1e-5 degrees. The cache is private.
- This verifies input identity and mask construction. No trained weights or evaluation definitions changed. New inference, causal interpretation and independent model generalization are separate questions.

## 2026-12-22 · Physical view order

- On `8e98b4b` the new test failed at import. `c6c7b70a10afffe129af5eba781f27b8ea83f846` adds a stable reference-view permutation for optional camera observations. It remaps modality subsets independently and exposes the inverse needed to score the original physical endpoints.
- `python3 -B -m unittest discover -s tests -v` passed 23 tests. `python -B tests/test_view_order.py` also passed all four cases in each of two evaluation environments. All 1,024 ten-view masks round-trip without exposing an unobserved first camera. Empty masks preserve ordering. Invalid and duplicate indices fail.
- This verifies indexing only. A model can depend on reference choice. Compare both image-only orders before attributing an effect to a pose measurement. Existing inference and benchmark protocols are unchanged.

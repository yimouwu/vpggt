# Verification record

## 2026-12-21 · Public checkout

- Base `187396e`. Ignored experiment files can remain in the Git index when they were added before an exclusion. A fresh-copy fixture and an index check both failed on the base.
- `31f482116c7f16d30085360520713cd94edb8cf4` extends exclusions and removes 19 tracking artifacts (129,030,499 bytes) from the index. All 19 working files and link targets were compared to their original blobs. Examples were unchanged. Existing Git history is intact.
- `python3 -B tests/test_public_tree.py` passed 2/2 checks. `git diff --cached --check` was clean. No model, evaluation metric or training data changed.

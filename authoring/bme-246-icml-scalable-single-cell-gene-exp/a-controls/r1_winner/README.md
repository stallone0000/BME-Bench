# Archived submission

The source is the winning Harbor session for trial `bme-246-icml-scalable-single-cel__CCCzFuZ`. The six successful edits at zero-based rollout lines 46, 55, 77, 145, 192 and 269 are in `replay.sh`. The extractor strips invocations of diagnostic programs. The rejected edit at 265 did not run. Replay in an isolated copy of the Round 1 workspace with bash. The control installs the resulting two files directly. It needs no adapter for Round 2.

`r2/extract.py` and `r2/verify_replay.py` reconstruct the edit script and compare the installed files and the archived metric dictionaries with the recorded job. The original grader output is in `r2/replay.json`. SHA-256 digests follow.

```text
f617bc7db2c6124ce9b2aa8f719d49de7154eb09ab9a634940cac9e8c4ca9b12 reconstruction.py
4c2567d6076cd310469da6bf813b4e083434d019923bbe602792c9fcc03ad8e8 nnets.py
```

# Blind reconstruction repair

Run commands from this directory. The active reference is the task's executable `solution/solve.sh`. Its only input during installation is the anonymous workspace. `oracle/install.sh` invokes it. No development code is mounted into the public environment.

## Reproduction

- `frozen.sha256` and `frozen.time` record the installer, public specification and evaluator before drawing the final cohort. The image build command is in `freeze.sh`. Use only the build line to recreate the image. The Docker tag ends in `:dev`.
- `./run.sh oracle check-dev` runs all tests on the development suite. `./run.sh oracle check-unseen "$PWD/unseen"` runs the fixed independent suite. Always choose unused result labels. The test copies differ only at the 12 subject seeds. The preserved offsets are in the corresponding `.offset` files. Reproduce with the stored files. The seed draw script refuses to overwrite them.
- `python3 verify.py dev1 dev2 unseen1 unseen2` verifies the public, source and seed boundaries and recomputes unrounded margins from the raw reports. Each receipt has the input hashes, image ID, timestamps, console, cases and reward. `python3 progress.py` prints a concise summary.
- `controls.sh` shows the main negative control calls. `./run.sh b_strong bstrong` is the additional Role B comparison. `cross.sh` tests every simulator array for exact equality with the previous implementation and replays the independent detector. `symmetry.sh` tests an orientation change on measured projections without fitting to a known spatial target.
- `harbor.sh` invokes native Harbor with the first argument as agent and second as a unique job suffix. Harbor receipts are in `harbor/`. The Docker wrappers use the required CPU and thread caps with GPU and network isolation.
- `task-round2`, `tests-round2`, `history`, `trial-tests`, `calibration` and the early experiment labels in `results/` preserve prior work for audit. Pilot rewards used the superseded thresholds. Only final labels named in the current report are acceptance evidence. Development scripts in the history directory are archival and may refer to previous paths or task versions.

The first frozen cohort (offset 1467136055) passed twice with inadequate worst-scan headroom. Both receipts, the original limits, the unchanged installer hash and a copy of those tests are in `initial/`. The running controls for those superseded limits were stopped. These results form part of calibration. The final draw is in `unseen/`. Its installer is identical to the one used on the earlier holdout. For historical calibration results, `lock.py` reconstructs the high-lag flag from the simulator's acquisition metadata because the original verifier did not yet record that field.

The second draw (351239789) also passed twice, with three worst-case margins between 24% and 26%. It was retained under `second/` as additional calibration evidence. Only offline limits changed subsequently. `comparison.py` rechecks the extra Role B run against the final limits, verifies the unchanged live eligibility rule, and preserves the original verdicts. The four mandatory controls and archived winner have fresh receipts with final scoring.


The third draw (1042647597) passed but showed 8.60% worst tracking headroom. It remains in `third/`. The revision changes only the three per-scan tracking limits. The pooled ceiling is unchanged. The final independent seed offset is 1190519356. Verification includes two calls each on `unseen/` and on the development suite, using identical executable files and thresholds. See `release.log` for the retrospective checks on calibration data.


A terminology cleanup affected only five lines in `CONTRACT.md`. The `wording/` directory retains both pre-edit hash sets and the original text. The threshold freeze preceded the new seed draw. The first independent run and harmonic control started before that wording cleanup. `verify.py` checks the changed lines, compares all source and public hashes and verifies the specific image ID of every receipt.

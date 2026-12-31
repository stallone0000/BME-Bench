# Round 2 verification

The final task snapshot is in frozen/. The original deployment has identical content. A later independent grading pass can replace tests/. The frozen SHA-256 list, the validation seed pair and the validation diff are local to this directory. Only the public inventory belongs in the blind handoff.

The launch script in the parent directory builds no images. It installs one candidate in an isolated disposable container, calls the mounted verifier, prints reward and results, and removes the named container at exit. The image contains only the environment. Numerical libraries use the single-thread settings of the verifier after startup.

Reproduction on the original ARM64 host from this directory, with the original task still deployed

```bash
set -eu
id=bme-180-naturemachin-cardiac-health-assess
(cd frozen && sha256sum -c ../locked.sha256)
tag=bmebench-a-$id:r2
docker build -t "$tag" frozen/environment
trap 'docker rmi -f "$tag" || true' EXIT
./audit.sh
for run in development-1 development-2 confirmation-1 confirmation-2 r1_winner strong_competent_baseline continuous decoupled_or_static standalone_bypass nop
do
    ./run-final.sh "$run"
done
./recheck.sh
python3 -B results.py
```

These commands replace the local run logs. An independent repeat can instead run ../run oracle with the absolute path to frozen/tests or confirmation and redirect stdout to a new file. Pass a control directory name instead of oracle to run a control. The scripts lock.sh and limits.py were used for authoring only. Reusing a frozen validation panel requires neither.

- replay.log, trial.json and replay-match.log record the archived grader replay and exact numerical comparison. The script verify-replay.sh reconstructs the installed sources from archived starter bytes and the preserved editing fragments.
- metrics.csv holds each of the 66 limits, headrooms and errors. The results script checks the repeat measurements, logged limits, resources, receipts and non-oracle failures. nop does not return waveform values.
- audit.sh uses the same dedicated image with the frozen tests and validation copy mounted read-only. scan.py checks the file inventory and upstream projection. The SHA-256 inventories include the public files, private grader and reference.
- Earlier studies and staging files are kept separately. The 16-subject-per-cell pilot in preliminary/ exposed the need for a larger population. Its results are excluded from the final discrimination matrix. The intermediate durations and error deltas in the report refer to that initial scale. Earlier authoring fragments and pilot logs are in experiments/. The fragments used their original staging paths and are not needed for reproduction. The working controls from the previous round are backed up in previous/.
- calibration2/ preserves the first full-sized calibration run before the two ActiveST adjustments. The final lock uses the same acquisition, receiver and estimator. validation.diff records the complete change between the final grader and the validation run. A launch typo before the first full-sized pilot created no scores. Its stderr is retained under preliminary/launcher-error.log and the intended control was launched using the correct installer.
- calibration3/ and calibration4/ retain the two last stages of calibration. Each changes.diff exposes the difference from the next stage. The full-sized winner receipt predates the last five ceiling changes. recheck.sh asserts byte-for-byte equality outside the five numbers, then verifies all decisions using the final limits in Docker. The other controls ran with the final limits. A rerun now uses the final limits directly.
- The panel plan and both complete repeat populations for the last stage are in calibration4/. Their unmodified errors and margins appear in calibration4/metrics.csv. They informed the last ceiling adjustment. The independent confirmation population was drawn after that change. validation.diff records the two new seeds.

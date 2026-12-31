# Round 1 verification files

The task and the five controls are pinned in frozen.sha256 and controls.sha256. Run the checks below from this directory. The parent A-REPORT.md lists the trial commands and the final results. For new executions, change the first argument to ./run to keep the original logs. The second argument selects the solution or control. A third argument optionally supplies a numeric root seed. The Docker tag is temporary and must be rebuilt before running.

* check.py verifies the final JSON and timing logs. The recovered solver uses the label winner. The independent root is recorded in validation.seed.
* integrity.py checks source identity, release files and metric limits. The parent audit.py also updates the public hash list.
* bash replay verifies the saved shell edits and reconstructs the archived winner locally for byte comparison.
* bash reader_check uses the built image for attention, covariance, capacity and permutation checks.
* initial contains historical files and an aborted pre-freeze run that still had old limits. pilots contains pre-freeze development tests. Neither contributes to release results.
* change.py, contract.py, limits.py, emit.py, model.py, paired.py and freeze.sh were authoring tools. They are unnecessary for verification. Re-running them can overwrite files or change the validation seed.

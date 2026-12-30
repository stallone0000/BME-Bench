# Evidence guide

* The release manifest is frozen.sha256. Build output is build-release.log. The validation base was drawn after this freeze.
* The packaged tests run directly for dev_release1, dev_release2 and all six release_ controls. The validation runs use a copy of the same grader with the base seed replaced. validation1 and validation2 use the same seed. replicate1 through replicate4 use the four additional bases in validate_seeds. replicate1_repeat checks exact reproducibility.
* replay.json and replay-check.txt compare the recovered winner on the archived version against the recorded solver evaluation.
* audit-release.log covers the public smoke, instrument execution, coordinate conventions, score definitions and strip permutations. anon.log records the public handoff.
* Earlier calibration and exploratory runs are retained separately for traceability. Only the exact log names used by report.py enter the release results.

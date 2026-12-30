# Round 1 evidence

The active release is in the adjacent task tree. See A-REPORT.md for results, A-STATUS.json for handoff state, PUBLIC-HANDOFF.md for the public digest, and PROVENANCE.md for upstream mapping. B and C reports from Round 0 remain historical. The five current controls are in a-controls/. r0-archive/ preserves the previous A report, public freeze, and replaced controls.

All new experiments are in r1/. The archived solver is reconstructed by recover.py from the recorded command trajectory. replay_check.py verifies source reconstruction and every archived case. The replay/ directory holds the Docker reproduction on the archived task. The task freeze is freeze.sha256. The seed-only variant is validation/tests/. check.py verifies analytic scoring. scan.sh checks both generated suites. The current Docker harness is r1/run.sh. Its four arguments are solution name, log directory name, reserved argument and optional absolute test directory. Use fresh log names to preserve evidence.

Earlier r1/pilot* and calib/ experiments precede the final solver. improved/ and calib2/ measured raw losses before setting ceilings. Their placeholder thresholds do not determine release rewards. Root-level run scripts, release logs and measurement directories predate Round 1.

r1/preflight/ contains the first holdout that became a calibration suite after the initial margin audit. The release freeze before validation is validation-freeze.sha256. The only later change removed one duplicated contract sentence. r1/report.py checks the release evidence, and r1/stable_caps.py records the three-suite calibration formula. Calibration scripts rewrite limits. Normal verification uses the frozen task as supplied.

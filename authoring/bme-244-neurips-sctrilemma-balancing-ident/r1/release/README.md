# Round 1 records

Use `python3 prove.py` for the release proof. The release folders end in
`-main`, `-main2`, `-blind`, `-blind2` for the oracle and `-release` for
the five controls. Each stores raw per-cohort values, wall time, hashes and
reward. The validation draw is recorded in `validation-seed`. See the Role A
report two directories above for the calibration history.

The `draft`, `first`, `second`, `oracle-probe`, and `oracle-cal*` folders
contain historical data. The preparation and freeze scripts record authoring
steps and can overwrite task files. Only the verification and reproduction
commands in the Role A report are needed for review.

# Evidence map

Use the parent A-REPORT.md and A-STATUS.json for Round 1. The report names the Docker result directories. Full results include per-regime means, replay diagnostics and checks. All data here are private.

* `bench-dev4` and `bench-val4` are the lower-contention timing pair. The other bench-dev and bench-val directories document higher-contention attempts.
* `bench-r0_winner`, `bench-strong_competent_baseline`, `bench-decoupled_or_static`, `bench-standalone_bypass` and `final-nop` are the five final controls.
* `frozen.sha256` is rooted at the task folder. `validation-tests` substitutes only the validation seeds. `final-audit.log` and `winner-replay.log` document additional checks.
* `sequential-tests` is the previous scheduling implementation. Its results are under final-dev1/2, validation1/2 and final-* except final-nop. The earlier calibration and pilot results use superseded thresholds.
* `archived-authoring` contains Round 0 copies and one-off authoring scripts. These are historical material. For reruns use the parent `run` launcher with new output directory names.

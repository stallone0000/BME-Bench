# Evidence index

* A-REPORT.md, A-STATUS.json and PUBLIC-HANDOFF.md describe the released files. PROVENANCE.md records the supplied full text and checked-out source.
* release/ contains the release image logs. run.sh invokes the Docker harness for one control or oracle. Use the commands in A-REPORT.md. measure_blind/ is the independent stress copy. The seed list is its only difference from the shipped verifier.
* verified/ records the five aggregate gates before the two individual ceiling adjustments. validation/ retains the extra calibration run's seed list.
* runs/, measure/, measure2/ and final/ are earlier diagnostics, including early uncalibrated runs with unit ceilings and the superseded raw pair metric. They are not release rewards.
* audit.py checks task layout, anonymity and the public hashes. scoring_checks.py exercises analytic and malformed families. report.py checks the release logs and writes the report and status. The shell scripts assume the task remains next to its private authoring tree.

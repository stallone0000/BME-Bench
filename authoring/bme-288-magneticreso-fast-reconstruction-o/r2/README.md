# Round 2 evidence

Start with ../A-REPORT.md. The final Docker receipts are the oracle_dev, oracle_dev2, oracle_fresh, oracle_fresh2 and named control JSON and log pairs here. The scanner writes each reward immediately before the JSON in the log. All task paths in prevalidation.sha256 are relative to the task root. The public digest excludes tests and solution.

* run_all reproduces the frozen verification, including automatic image cleanup.
* check executes one named scanner run. Its optional second argument sets a new seed base only in the container's temporary workload copy.
* audit runs the physical consistency checks on development and validation scans.
* validate.py checks the logged rewards, public and private limits, frozen digests, repeatability, failed controls and margins. Run with python3 -B.
* report.py derives the private report and status from validated receipts.
* oracle_pilot and oracle_cal through oracle_cal3 are the four threshold calibration batches. Ignore the provisional limits inside their logs. freeze.log records the chosen limits.
* previous, calibration and unstratified are historical material. The provisional workload and build scripts document development only. Running finalize would draw a new seed and replace the recorded validation run.

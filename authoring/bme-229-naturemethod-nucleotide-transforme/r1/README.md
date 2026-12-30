# Round 1 evidence index

The benchmark lives in the task tree. The files under this directory are private authoring evidence.

* manifest.sha256 records the complete handoff tree. audit.py checks the source mapping, anonymous public surface, Harbor parsing and limits from the authoring directory.
* old/ is the reconstructed Round 0 winner against its archived environment and tests.
* dev_a/, dev_b/, calibration_final/, val_a/ and val_b/ contain the official oracle runs. calibration/ and validation/ contain the corresponding private test copies. paired.log records checks of distinct inputs and the frozen encoder set.
* The six control directories are named after the scripts in ../a-controls/. Each contains the raw verifier files. run.sh accepts an output name, in-container installer and optional test directory. probe.sh checks state transitions, and paired.sh checks the alternate suites. Always use the specified private image tag.
* finish.py validates the matrix and creates the report and status. verify_report.py independently checks resulting scores, counters and public hashes. Run both here.
* exploratory/ preserves earlier design and calibration experiments, including the separate random-encoder stress test. Only the final task's solution/solve.sh installs the canonical oracle.

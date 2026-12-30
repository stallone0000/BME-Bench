# Docker verification records

The parent directory contains the report, provenance, public checksums and `gate` runner. The CPU development tag uses the task ID between `bmebench-a-` and `:dev`. Build the task's environment directory with that tag before a rerun. The runner takes the control name, suite name and repeat ID. Use a new repeat ID to preserve existing receipts.

* `locked.sha256` covers every shipped file relative to the task root. The validation copy in `heldout` changes only the five seeds recorded in `seeds.txt`.
* `oracle-dev-{1,2}` and `oracle-fresh-{1,2}` are the final acceptance runs. `oracle-replay-1` uses the original independent workload in `b-replay` with only the 25 ceiling entries updated. The original unmodified suite and superseded author files are retained in `original`.
* The five control directories end in `-dev-1`. Control source files live in the parent's `a-controls`.
* Run `python3 -B verify.py` to check task hashes, seed independence, repeated output digests, limits, arithmetic, runtime and wrong-control receipts. The report and status generator is `report.py`.
* Earlier development probes and the two failed calibrations are retained separately. The shell logging wrapper used on the early pilots attempted to read an optional stderr file after the verifier exited. Each verifier produced a complete JSON result and reward. The runner now checks for the file first. `rescore.py` recomputes margins using the public limits without regenerating any signals. It does not change archived rewards.
* `geometry.py`, `physical.py`, `adversarial.py` and `weights.py` are private checks. They ran in the same offline image with the corresponding tests on the Python import path. The stress probe needs an installed reference receiver. The weight check reads the official checkpoint through a read-only mount at `/input`.

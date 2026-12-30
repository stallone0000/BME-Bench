# Qualification inventory

Use the suffix in the file named final for the accepted runs. The full table is in ../A-REPORT.md. Each run subdirectory contains run.log and results.json. The shell echo before extracting the JSON adds one final newline. Identical results are compared as bytes. The file evidence.json is a computed summary.

* restore.py verifies the original edit commands, intermediate listing and final sources. Numbered files are the exact edit-bearing commands. replay1.sh is for separately rebuilding and running the old image. The old verifier JSON is original.json.
* ../run2.sh deploys an individual solution and the verifier in an isolated copy. The only optional generator override is a root seed. ../rerun2.sh checks hashes, repeats qualification and cleans up the image.
* freeze.sh hashes every task file before drawing a validation root and building the tagged image. The stored freeze and validation files are inputs to reproduction. Do not run freeze.sh over an existing suffix.
* ../validate2.sh runs check.py with new signed test strokes to verify cable and sleeve dynamics and seed coverage. contract.py compares the public and private limits. summarize.py checks verdicts and RMS pooling. report.py writes the report and status only after the required checks pass.
* The numbered development logs, prototypes, tuning_controls and old_baseline are historical evidence. Only the final paths recorded in control.sha256 and the matching task freeze define the current qualification. Candidate versions changed physics, actuator limits, trial counts and score definitions. Early score files should not be reinterpreted under the current limits.

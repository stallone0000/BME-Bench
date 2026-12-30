# Reproducing the Round 1 evidence

From this directory, run `bash reproduce_all.sh` to build and run the Docker matrix and the subsequent blind verification with offset 161803. The original `matrix.sh` covers the calibration matrix. The serial launcher sets the two-CPU limits and four thread variables, disables networking and removes containers on exit. The tag is dedicated to this task. The archived replay uses the archived tests, the original eight recovered modules and the identical platform backend.

`results/<name>/verifier/results.json` contains every case and all twelve raw costs. `reward.txt` is the binary verdict. A fresh run replaces the named output. `python3 -B verify_evidence.py` checks the evidence and regenerates the public manifest. `python3 -B report.py` writes handoff documents after verification.

The archived gate, dev, repeated dev, prospective cohorts and controls are separate installs. The strong control uses robust deformable propagation, photometric exposure fitting and an image-based translation correction. The independent-frame control uses joint nonrigid CT fitting with no temporal map composition. The central control fits a pooled model and exports its weights. The no-op control retains all starter code. Each control runs the complete verifier.

Earlier calibration files are kept under `pilots/` for audit. Only the first-exposure results in `locked_model/` are used to check for cost or phase changes after calibration. They include partial runs superseded during development. Two pilot commands restarted verification after an in-place change to the shell entrypoint. The redundant passes were stopped and the frozen runs were started in new containers. No failed or interrupted pilot is used for the binary verdicts.

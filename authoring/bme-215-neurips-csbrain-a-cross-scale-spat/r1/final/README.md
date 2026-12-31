# Evidence layout

Each run directory has a complete worker report in results.json, the exact binary reward in reward.txt, and combined stdout and timing in run.log. Validation includes a copy of the tests with only the cohort seed changed. All named controls use the same development verifier. task.sha256 is relative to the task directory and controls.sha256 to the private authoring directory. audit.log records the independent numeric, threshold, physical and source checks.

To reproduce from the private authoring directory, run `./run build` and `./audit`. The command `./run oracle trial-dev` uses development data. The command `./run oracle trial-validation 582021973` uses fresh validation data. To repeat a control, substitute its directory name for oracle and choose a new output label. Labels must be unused. The runner creates r1/<label> and never overwrites a prior run. Remove only the task-specific r1 tag after testing.

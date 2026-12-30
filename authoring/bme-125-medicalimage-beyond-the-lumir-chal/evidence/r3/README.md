# Registration repair evidence

Use `current.sha256` from the benchmark root for the release tree. `release.sh` builds the approved tag and runs all controls and six paired suites into `ready/`. The report contains commands for an isolated replay. `verify_contract.py` checks the upstream integrator and the diff from the frozen verifier. `report.py` checks both runs against each other and the pre-calibration case records before generating the private handoff.

Only `ready/` is release evidence. The other directories preserve experiments in chronological order.

| Directory | Optimizer | Purpose |
|---|---|---|
| pilot | candidate.py | Original ceilings and archived verifier regression |
| release | first.py | Partial-volume adjustment and additional focal-change failure |
| final | intermediate.py | Curvature-based refinement and anisotropic regression |
| verified | Current | Frozen estimator with provisional ceilings |
| ready | Current | Final image, ceilings, controls and paired seeds |

The earlier file `original.py` is the incoming reference. `frozen-metrics.py` and `original-contract.md` retain the input grading thresholds.

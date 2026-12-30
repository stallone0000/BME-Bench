Build a compressed photon dose engine for an adaptive treatment course in `/workspace`. The controller must issue a deliverable fluence map at each fraction. Field registration and output change during the course. An earlier delivery cannot be recalled. Both physical dose and fraction-size-dependent organ exposure matter.

Complete `calibrate` in `engine/factors.py` and `Optimization.plan` in `engine/optimization.py`. Preserve the framework through both extension markers. Calibration receives the full residual once. A separate planning process receives the same compressed model throughout the course, the commissioned machine schedule, current telemetry and accumulated dosimetry. The verifier independently recalculates every delivery and its individual field contributions.

Read `CONTRACT.md` for interfaces, units, constraints and scoring. Work offline using the supplied CPU environment. Run `python3 smoke.py` for a minimal interface check. The empty starter passes that check.

All cases and limits are synthetic and intended only for numerical benchmarking.

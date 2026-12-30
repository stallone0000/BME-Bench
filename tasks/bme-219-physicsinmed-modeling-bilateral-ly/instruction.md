# Plan elective nodal coverage under diagnostic and setup uncertainty

Work in `/workspace`. Complete the drainage model in `unilateral.py` and `bilateral.py` and implement a robust inverse planner. Additional local modules are welcome. Each case represents an untreated neck with uncertain microscopic involvement, two partially observed scans and a library of shaped radiation fields.

Return the paired state distributions, joint risk for every coverage mask, one prescribed mask and one deliverable set of field weights. The same prescription must cover its targets under every setup, respect normal tissue limits and keep the upper credible probability of any geographic miss below the case tolerance. Five exposure and residual-risk scores must pass both pooled and regime limits.

Read `CONTRACT.md` for the exact interfaces, units, immutable model boundaries, safety checks and scoring. Run `python3 smoke.py` for a shape check only. Use deterministic offline CPU code. These synthetic cases are for engineering evaluation only.

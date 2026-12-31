# Plan bilateral elective irradiation with uncertain organ function

Work in `/workspace`. Complete the drainage model in `unilateral.py` and `bilateral.py` and implement the inverse planner. You may add local modules.

For each untreated neck phantom, return the paired state distributions and geographic miss probabilities for all masks. Choose a prescribed mask and one set of field weights that satisfies the imaging, setup and dose-volume constraints. Dynamic projections give indirect evidence of organ function. Background uptake, scanner drift and artifacts obscure which tissue carries the most function. Your plan is scored on functional exposure in each of three organs, integral exposure and dose-dependent residual disease burden.

Read `CONTRACT.md` for the interface, immutable model boundaries, data semantics, safety checks and all scoring rules. Use deterministic offline CPU code. Run `python3 smoke.py` for a shape check only. All cases and endpoints are synthetic and for engineering evaluation only.

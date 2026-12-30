Implement two stages of a photon fluence planning engine in `/workspace`. The equipment can store only the supplied sparse pattern and a pair of thin arrays. It must predict dose for an optimized plan and for field adjustments. Inaccurate sensitivities can also misdirect the planner when a nearby organ competes with target coverage.

Complete `calibrate` in `engine/factors.py` and `Optimization.plan` in `engine/optimization.py`. Preserve the framework through both extension markers. Calibration has access to a full-dose residual. The planner runs separately and receives only the calibrated representation and case metadata. The verifier independently recalculates the submitted fluence on both models.

Read `CONTRACT.md` for the interfaces, physical conventions, safety checks and quantitative requirements. Run `python3 smoke.py` for an interface check. The starter passes this check with an empty plan. Work offline using the supplied CPU environment.

All cases are synthetic. These outputs are for a numerical benchmark only.

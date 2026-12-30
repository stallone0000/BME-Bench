Repair the native derivative kernel and implement patient-specific 4D motion tracking for short-axis cardiac cine data in `/workspace`. Recover myocardial motion, local shape change and end-diastolic contrast from a noisy acquisition with incomplete, temporally mixed slices. The delivered field must preserve local orientation and reconstruct the clean series, including regions without reliable measurements.

Read `CONTRACT.md`. Edit `discretize_grid.cpp` and `motion.py` in place. Keep the supplied renderer and binding intact. Your native implementation will be evaluated on the geometry you fit, and the grader independently reconstructs volumes and measures material tracking, local volume change and dynamics. All accuracy and safety limits apply together.

Work offline on CPU. Run `python3 smoke.py` to check compilation, imports and return shapes. It does not assess correctness. Leave the source files in the workspace for verification.

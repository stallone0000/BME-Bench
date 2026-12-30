# Recover pulse dosimetry from water chemistry

A test beam delivered the correct total dose but the pulse monitor lost its individual readings. You have the programmed pulse sequence and a gated, noisy chemical readout from one water cell. Reconstruct the delivered pulse doses and predict the transient response of a second cell with a different dissolved oxygen concentration.

Work inside the scientific code in `/workspace`. Implement `UnitCell.reconstruct` in `unit_cell.py` and `advance` in `ode_functions_solver.py`. The existing replay driver uses both to produce the scored traces. Preserve the supplied reaction network and instrument interface. Use only the offline CPU environment.

Read `CONTRACT.md` for the physical conventions, measurement model and grading requirements. Run `python3 smoke.py` for a small interface check. The hidden tests evaluate pulse reconstruction, concentrations, acidity and pathway turnover across the entire exposure and recovery. This is a simulated laboratory phantom exercise.

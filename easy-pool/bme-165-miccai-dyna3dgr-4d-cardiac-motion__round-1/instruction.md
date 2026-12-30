Repair the native volumetric derivative kernel and recover myocardial motion from a short-axis cardiac cine acquisition in `/workspace`. A moving packet of tissue changes shape, conserves spin content and retains a history of spatially selective preparation pulses. The measured slices also contain through-plane coupling, temporal exposure, receiver drift and incomplete data. Deliver the material trajectories, local shape factors and equilibrium contrast needed to reconstruct the unprepared series.

Read `CONTRACT.md`. Edit `discretize_grid.cpp` and `motion.py` in place. Keep the supplied renderer and binding intact. Native derivatives are checked on the fitted geometry. The verifier independently reconstructs the series and measures mechanical and imaging accuracy across acquisition regimes.

Work offline on CPU. Run `python3 smoke.py` for a build and interface check only. Leave the two source files in the workspace.

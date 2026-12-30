Repair the native volumetric derivative kernel and recover myocardial motion from an interleaved short-axis cardiac cine acquisition in `/workspace`. The heart wall contracts with regional delay and its intrinsic shape responds over time. A preparation pulse acts on a moving, deforming distribution of spins. Exchange between two longitudinal pools carries its effect into later readouts. The measured volumes also contain line-dependent exposure, paired-slice leakage, drift and missing data.

Read `CONTRACT.md`. Edit `discretize_grid.cpp` and `motion.py` in place. Keep the supplied renderer and binding intact. Deliver the material trajectories, local shape factors and equilibrium contrast. The verifier independently reconstructs the unprepared series, checks native derivatives on fitted geometry and tests mechanical safety over the entire closed cycle.

Work offline on CPU. Run `python3 smoke.py` for a build and interface check only. Leave the two source files in the workspace.

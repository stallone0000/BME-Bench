# Calibrate ventricular recovery and program a pacing train

Complete the inference modules in `/workspace`. Each simulated ventricle has ambiguous resting electrograms and a sequence of rapid calibration beats. Timing errors persist across recordings. Conduction in a rapid beat depends on how the preceding wavefront reached each part of the wall.

Recover the intrinsic focus, regional conduction and recovery properties, contact offsets and local deflections. Predict the response to every accessible lead. Commit to one lead and an energy-feasible five-pulse program that limits both typical and worst completion times.

Read `CONTRACT.md` for the full model, interface and acceptance criteria. Edit below the markers in `integral_transform.py` and `predict.py`. You may add local helper modules. Run `python3 smoke.py` for an interface check. Evaluation is offline and CPU-only.

This engineering phantom has no clinical use.

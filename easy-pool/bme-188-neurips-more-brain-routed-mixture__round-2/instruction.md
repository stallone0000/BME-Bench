# Restore the visual fMRI adapter

A lab needs comparable visual fields and decoder conditioning across subjects. A localizer supplies known fields. Three rapid runs repeat the same stimuli in different orders. Fast contrast adaptation resets at run boundaries while a slower vascular state carries over. Some activation arrives late in a different voxel. The eye tracker loses its origin and the scanner mixes planes with uncertain alignment.

Work in `/workspace`. Implement the three missing methods in `brain_moe_encoder.py` and `routers.py`. Calibrate voxel sensitivities, construct the gaze-dependent response maps, register each tracker epoch and recover one canonical field per stimulus. The existing frozen hierarchy must consume these fields and return the conditioning tensor.

Read `CONTRACT.md` for the acquisition equations, interfaces, permitted edits, scoring and limits. You may add local Python helpers. Run `python3 smoke.py` for a minimal interface check. Evaluation runs offline on independent research phantoms with hidden reference fields.

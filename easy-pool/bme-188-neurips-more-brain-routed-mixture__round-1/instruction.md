# Restore the visual fMRI adapter

A lab is transferring a frozen visual decoder between subjects. A localizer supplies known fields. Three rapid runs repeat the same stimuli in different orders. Earlier events suppress later responses, the eye tracker loses its origin, and the acquisition mixes paired planes. The lab needs comparable stimulus fields and reproducible decoder conditioning across subjects.

Work in `/workspace`. Implement the three missing methods in `brain_moe_encoder.py` and `routers.py`. Recover voxel sensitivities, construct the gaze-dependent response maps, register each tracker epoch and recover one canonical field per stimulus. The existing model must consume the fields through its frozen hierarchy and return the conditioning tensor.

Read `CONTRACT.md` for the acquisition equations, interfaces, permitted edits, scoring and limits. You may add local helper modules. Run `python3 smoke.py` to check the interface. This tiny fixture carries no accuracy signal. Evaluation runs offline on independent research phantoms with hidden reference fields.

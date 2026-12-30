# Restore the visual fMRI adapter

A lab is transferring a frozen visual decoder between subjects. The localizer has known stimulus fields. In the rapid runs, repeated stimuli appear in different orders, the tracker loses its origin and some slices are damaged. The lab needs comparable stimulus responses and reproducible downstream conditioning across subjects.

Work in `/workspace`. Implement the three missing methods in `brain_moe_encoder.py` and `routers.py`. The existing model must accept the localizer and scan, recover the subject's response maps, register the gaze epochs and return a canonical field for every stimulus. The frozen probe consumes those fields directly. Preserve its weights and computation.

Read `CONTRACT.md` for acquisition conventions, permitted changes, scoring and limits. You may add local helper modules. Run `python3 smoke.py` to check the interface. This tiny fixture carries no accuracy signal. The offline evaluation uses independent research phantoms with hidden reference fields. No image synthesis, checkpoint download or training service is required.

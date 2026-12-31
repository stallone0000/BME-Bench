# Recover motor rhythms during cap and head motion

A wearable EEG recorder shows brief changes in one or both motor bands. A real response can be unilateral or limited to a single band. Posture changes also move ocular and muscle activity into the same spatial fields. The recorder can transiently alter its frequency response within one trial. Contact telemetry remains available throughout most of the recording.

Implement the observation stage of the existing adapter below the editable marker in `/workspace/model.py`. You receive raw patches, nominal lead fields and a separate calibration cohort. The fixed deployment module consumes your observation grid, subject prior and log precision. Only its decoded outputs count.

Read `/workspace/CONTRACT.md` for the recording model, interface, budgets and acceptance criteria. Run `python3 smoke.py` for an interface check. Work offline on CPU and leave the fixed deployment path intact.

This is a synthetic signal recovery experiment for research. No clinical interpretation is intended.

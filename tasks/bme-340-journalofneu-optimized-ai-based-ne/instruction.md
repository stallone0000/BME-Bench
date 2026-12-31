# Recover visual responses from rapid fMRI runs

A visual localizer works on clean stimulus averages. In new acquisitions, vascular timing and gain vary across cortical parcels and runs. Nearby events overlap, and the decoder responds to nuisance fluctuations as if they were stimulus information.

Extend the preparation and regression modules in `/workspace` to recover the impulse responses and stimulus-specific activation patterns from raw run data. Preserve both structural and contextual information under the fixed downstream readouts. Each subject comes with a localizer and some known calibration stimuli. The remaining stimuli have no supplied targets.

Read `CONTRACT.md` for the API, acquisition conventions, physical bounds and error limits. Implement both extension points. Use `python3 smoke.py` for an interface check. The verifier calls the Python pipeline directly. Work offline on CPU and leave the completed modules in place.

# Recover ventricular activation and choose a pacing site

Complete the two inference modules in `/workspace`. A catheter records an intrinsic beat and two controlled beats at the same contacts. Each recording has several candidate deflections. Local activation may be absent from the list, and registration errors can move all three recordings together.

For each simulated ventricle, identify local deflections, locate the intrinsic focus and estimate the regional conductivities. Return a physically consistent baseline map and the response to every permitted epicardial lead. Choose a site that minimizes completion time while avoiding a poor outcome under the true tissue properties.

Read `CONTRACT.md` for the measurement model, API and acceptance criteria. Edit below the markers in `integral_transform.py` and `predict.py`. You can add local helper modules. Run `python3 smoke.py` for an interface check. Evaluation is offline and CPU-only. The fixture contains no accuracy target.

This is a synthetic engineering study. Its planning outputs have no clinical use.

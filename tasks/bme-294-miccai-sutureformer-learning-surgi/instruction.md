# Forecast a curved needle drive from an endoscope

A bench robot repeats a suturing stroke under changing projection, tissue motion and load. The video feed ends partway through the drive. Extend the existing navigation system in `/workspace` to forecast the remaining needle-tip trajectory from the available crops, sparse annotations and a set of recorded calibration strokes. Each stroke includes a pre-drive strain measurement. The fixture can yield and recoil under load. No drive telemetry or future images are available.

Implement the observation-conditioned goal sequence in `guidance_extrapolation.py` and the navigation policy in `model.py`. Both modules must change and run through the supplied evaluator. Leave its batching, action integration and input processing intact. You may add local helpers.

Read `CONTRACT.md` for the physical setting, tensor conventions, operating limits and scoring. The evaluator checks path accuracy, motion and directional uncertainty across multiple regimes. Work offline on CPU and make inference deterministic. Run `python3 smoke.py` to check interface compatibility. The smoke test has no accuracy targets.

This is a simulated forecasting task. It does not command a robot.

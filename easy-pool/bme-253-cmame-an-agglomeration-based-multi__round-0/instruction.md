# Recover focal pacing in an insulated cardiac sheet

The mapping camera has lost pixels and its baseline drifts during each pulse. Reconstruct the spatial dose delivered by multiple contacts using three early optical exposures and the tissue state immediately before stimulation. Small residuals in the camera frames alone can conceal substantial errors in local dose or later propagation.

Work in `/workspace`. Complete the grouped transfer in `poly_utils.h` and implement the inverse estimator in `estimate.py`. The transfer goes into the cardiac replay solver. Your estimated stimulus drives that solver beyond the observed interval. The grader evaluates the high-dose cores, surrounding tissue, spatial changes, regional dose and delayed voltage. Both aggregate performance and every individual regime must pass.

Read `CONTRACT.md` for units, registration, interfaces and acceptance criteria. The supplied serial C++ and Python operators are available offline. Run `python3 smoke.py` for a small interface check. Submit only the two edited source files in place. No training data, downloads or GPU are needed.

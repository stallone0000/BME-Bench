# Restore a sparse radiography reconstruction service

A bench scanner acquires a few transmission images of each thoracic phantom. Two reference views stay locked. The remaining detectors can drift across rows, and some exposures contain unflagged faults. Recover a quantitative 3D attenuation volume and the detector displacements from the calibrated counts. A visually plausible chest can still put too much material in the lungs or erase dense structures.

Work in /workspace. Implement the differentiable detector in ct2xrays.py and the measurement conditioning in the editable section of image_noise_diffusion.py. Both are part of the installed reconstruction service. Keep the frozen population model, sampling engine and worker intact. The verifier calls this pipeline directly. No standalone submission or additional entry point is used.

Read CONTRACT.md for geometry, interfaces, physical limits and scoring. Run python3 smoke.py for a single interface check. The supplied model and training statistics are available offline. No retraining or external data are needed. This is a simulation exercise only.

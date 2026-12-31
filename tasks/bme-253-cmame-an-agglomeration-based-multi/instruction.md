# Diagnose intermittent loss of focal pacing

A cardiac sheet phantom is stimulated four times with the same contact array. One contact partially fails on one shot. Between shots, the tissue starts from different refractory states and the camera can shift and change sensitivity. Overcorrecting optical changes can hide the failed contact. Treating them as pacing changes can implicate intact contacts.

In `/workspace`, complete the grouped transfer in `poly_utils.h` and implement the spatial dose estimator in `estimate.py`. Return a dose map for every shot from three early optical exposures per shot. The verifier uses your transfer and dose maps to replay the tissue beyond the last image. It checks absolute reconstruction, within-array changes, regional charge and delayed voltage in every regime and overall.

Read `CONTRACT.md` for the experiment, interfaces and acceptance rules. Run `python3 smoke.py` for a small interface check. Submit only the two edited files in place. The supplied C++ and Python operators run offline on CPU.

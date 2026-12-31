# Recover myocardial motion from tagged MR

A cardiac imaging team needs to map the ventricular wall at end systole back to its material coordinates at end diastole. Repeated tag patterns, signal loss and imperfect tracks can make a locally good match imply the wrong tissue strain.

Implement the two-resolution feature extractor in `/workspace/models/lku2d.py`. You can add helper modules under `models/`. The installed registration engine learns a feature readout from the pair's tracks and computes the deformation used for grading. Your features must work across acquisitions while keeping the resulting field smooth and orientation preserving in the wall.

Read `/workspace/CONTRACT.md` for the acquisition model, API, coordinate conventions, metrics and limits. Run `python3 smoke.py` from `/workspace` for an interface check. Work offline on CPU. Leave the engine intact.

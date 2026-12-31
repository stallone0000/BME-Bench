# Recover a synchronized ventricular cine

A short-axis stack was assembled across multiple breath holds. The scanner assigned the same nominal trigger times to every slice. Segmented points now disagree across slices, and some contours are incomplete. The end-diastolic reference and the calibrated motion decoder remain available.

Implement the posterior branch of the mesh model in `/workspace/modules.py`. For each examination, recover the motion of both ventricular cavities over one synchronized beat and the acquisition clock error of each slice. Your output will drive the frozen decoder. The evaluation checks vertex placement, surface orientation, acceleration, chamber volumes, longitudinal strain and trigger timing. Large errors in a single acquisition regime or a physically invalid decoded case can fail the entire submission.

Read `/workspace/CONTRACT.md` for the array layout, acquisition assumptions, allowed edits, measurements and limits. Run `python3 smoke.py` from the workspace to check the interface. The smoke example is a clean calibration case. It provides no accuracy assessment. Work offline on CPU. No training data, external weights or risk labels are needed.

# Synchronize two ventricular motion readouts

A short-axis cine stack and a displacement-encoded acquisition share a trigger clock for each slice. The tracker sometimes blends in an earlier or later view. The phase stream has wrapped, and its reference can change mid-beat. Neither stream records the transition times. The end-diastolic anatomy and calibrated motion decoder remain available.

Implement the posterior branch in `/workspace/modules.py`. Recover one synchronized motion code for both ventricular cavities and the trigger errors of all six slices for each examination. The decoder drives the surface, acceleration, volume and longitudinal strain measurements. Both overall performance and performance within each acquisition regime count. Every decoded case must pass physical checks.

Read `/workspace/CONTRACT.md` for the observation model, interface, allowed edits, measurements and limits. Run `python3 smoke.py` from the workspace for a single interface check. Work offline on CPU. The data are synthetic and require no external weights or training set.

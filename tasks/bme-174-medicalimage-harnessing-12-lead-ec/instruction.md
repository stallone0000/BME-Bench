# Recover ventricular response from paced ECG

A lab has four noisy paced recordings from each ventricular wall phantom. Electrode disturbances can obscure the changes that matter most when a fifth pacing pattern is combined with a stronger challenge. Recover the resting duration of the action potential and its challenge-induced prolongation at every mesh node. Deliver clean, physically consistent ECGs for all five conditions.

Work in `/workspace`. Extend the existing `ElectrophysiologyAPDmap.fit` and `PseudoEcgTetFromVM.predict` methods. The supplied pipeline constructs the anatomy, duration template and electrode geometry. Keep its fixed code intact. Your implementation must work offline on CPU and generalize across geometries, fibre orientations, activation maps and acquisition noise.

Read `CONTRACT.md` for the data model, editable regions, physical conventions and grading criteria. Run `python3 smoke.py` for a shape and type check. It supplies no evidence of physiological accuracy. The verifier evaluates your code directly in memory. Leave all required source in the workspace.

This is a synthetic inverse modelling study. Its challenge levels have no clinical dosing interpretation.

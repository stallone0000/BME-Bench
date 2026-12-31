# Recover a four-site gait recording

A wearable test rig records an instrumented walk after a clean calibration stride. Field sensors can move in their straps and lose packets. Real changes in pace, symmetry and impact shape must survive correction. The downstream assessment uses overlapping windows and has separate outputs for screening, broad group and subtype. Those probabilities must agree even when the original heads disagree.

Extend the supplied Python modules in `/workspace`. Implement `FoldStandardizer.restore` in `normalization.py` and `HierarchyConsistencyLoss.reconcile` in `losses.py`. The verifier runs the frozen ten-output network on your restored waveform. It checks physical validity, probability consistency and quantitative accuracy against clean recordings across hidden conditions.

Read `/workspace/CONTRACT.md` for the signal conventions, interfaces, scoring rules and limits. Use `python3 smoke.py` for one interface check. Keep the solution deterministic, offline and CPU-only. Leave the frozen model and its weights unchanged.

This is a simulated engineering test. Its output is unsuitable for diagnosis or treatment.

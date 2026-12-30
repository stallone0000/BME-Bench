# Recover a moving myocardial slab

A short-axis cardiac MR service has moved to a simultaneous three-plane protocol. Signal from neighboring planes can create convincing false edges. A second pulsating cavity may dominate an entire plane's component scores. A sequence of plausible contours can still imply that myocardial tissue appears or disappears during systole.

Extend the supplied component processor in `/workspace/component.py`. The service needs one left-ventricular identity throughout the slab, nested endocardial and epicardial contours, and consistent measurements of cavity emptying, regional thickness and through-plane shape as the slab shortens. The acquisition includes slice calibration and a longitudinal navigator. There are no target annotations, source images or external model weights.

Read `/workspace/CONTRACT.md` for the full interface, physical model, measurements and acceptance limits. Implement `ComponentRefiner.associate` and `ComponentRefiner.delineate` and any helpers below the extension marker. Keep the supplied analysis, driver and priors intact. Run `python3 /workspace/smoke.py` for a stationary interface check.

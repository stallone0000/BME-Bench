Commission a heated, tendon-driven probe in a moving phantom. Track the tip and its direction while the shaft passes through two compliant sleeves. A command spends one interval in the drive queue. Sleeve deformation and heating change subsequent cable travel. Heat from friction adds to the exposure of two protected regions. The camera sees only part of the probe. All setpoints are current.

Work offline in `/workspace`. Extend the estimator in `wbc/cosserat.py` and the controller in `wbc/control_node.py`. Deliver a deterministic closed loop that estimates the current backbone and trims the embedded drive on every sample.

Read `CONTRACT.md` for the interfaces, timing, physical model and acceptance limits. Run `python3 smoke.py` for a single interface check. It does not evaluate performance or safety.

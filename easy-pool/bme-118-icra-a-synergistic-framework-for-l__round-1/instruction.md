Commission a steerable, heated probe in a moving phantom. Track both the tip position and the distal pointing direction. Two protected regions move alongside the shaft. Heat accumulates separately in each and reduces the clearance available later in the run. The camera sees only part of the probe, the installed cable guides couple the sections, and the reference bus supplies only current setpoints.

Work offline in `/workspace`. Extend the existing estimator in `wbc/cosserat.py` and the drive controller in `wbc/control_node.py`. Deliver a causal, deterministic closed loop that estimates the current backbone and trims the embedded drive at every sample. The evaluator advances the instrument from those outputs.

Read `CONTRACT.md` for the complete interface, physical conventions and acceptance limits. Run `python3 smoke.py` for one interface check. It does not evaluate performance or safety.

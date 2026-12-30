Commission a three-section tendon-driven instrument in a motion phantom. The tip must follow a moving target while the entire shaft keeps clear of protected structures. The built-in controller was calibrated for a different transmission and load. The camera cannot see the complete shaft.

Work in `/workspace`. Extend the existing estimator in `wbc/cosserat.py` and the drive controller in `wbc/control_node.py`. Deliver a causal, deterministic closed loop that estimates the current backbone and trims the embedded drive at every sample. The evaluator advances the physical instrument from those outputs. Preserve the interfaces and use the installed CPU stack offline.

Read `CONTRACT.md` for the measurement timing, units, simulator conventions, allowed files and all acceptance limits. Run `python3 smoke.py` for a single interface check. It does not assess tracking or safety.

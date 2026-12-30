# Recover conformational switching in a helical bundle

A stochastic trajectory decoder receives a noisy start and an intermediate sample in a different coordinate frame for each transition. The equilibrium ensemble describes collective motion. A single helix can also slide and rotate into a transient state absent from that ensemble. Persistent readout offsets can look like slides, detector calibration can change during a run, and entire chains can disappear.

Implement `INTERP_MATCHER.recover` in `/workspace/interpolant_matcher.py`. Return both fields for the existing drift update. Reconstruct the clean endpoint in each record's physical frame while preserving rigid chain geometry, inter-chain contacts, fast motion and quiet intervals.

Read `/workspace/CONTRACT.md` for the interface, physical model, constraints and scoring. Local helper modules are allowed. Work offline on two CPU cores. Run `cd /workspace && python3 smoke.py` for an interface check.

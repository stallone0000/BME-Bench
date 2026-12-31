# Resolve cooperative switching in a helical bundle

A stochastic trajectory decoder receives two distorted readouts for each transition. A single helix can switch conformation, or two can move in opposite directions together. A registration fault can mimic the entire slide and spin of a real switch. The two readouts have independently changing calibration errors and whole chains can disappear.

Implement `INTERP_MATCHER.recover` in `/workspace/interpolant_matcher.py`. Return both fields for the existing drift update. Recover each endpoint in its own physical frame while preserving rigid chain geometry, inter-chain contacts, rapid transitions and quiet intervals.

Read `/workspace/CONTRACT.md` for the interface, physical model, constraints and scoring. You may add local helper modules. Work offline on two CPU cores. Run `cd /workspace && python3 smoke.py` for an interface check.

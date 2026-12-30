Repair the live masked EEG reconstruction path in `/workspace/spatial.py`. A research recorder transmits partial 100 ms frames from a changing set of electrodes. Its channels have different acquisition delays, wandering baselines and gain changes. Some packets have contact faults. The consumer needs both the ongoing activity and the contribution associated with the experimental protocol, aligned to the same clock.

Implement `SpatialLearner.adjoint` and `SpatialLearner.recover`. Each frame is committed before the next arrives. A plausible sum can conceal mixing between branches, and a discontinuity at a frame boundary can look like a real event.

Read `/workspace/CONTRACT.md` for the interface, timing, acquisition model, edit rules and all acceptance criteria. Run `python3 /workspace/smoke.py` for a short interface check. Work offline on CPU. These synthetic recordings are for engineering evaluation only.

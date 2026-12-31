Repair a motor-interface pipeline for a degrading 96-contact cortical array. The lab has intact calibration recordings, a frozen causal neural encoder and a per-session velocity probe. Live data have missing contacts and unmarked electrical faults. Dropping bad intervals would interrupt the cursor stream. Overcorrecting them can erase real movement or create motion during a hold.

Implement the two streaming stages in `/workspace/core/encoder.py` and `/workspace/core/probe.py`. Recover the intact field at each clock tick, then decode the simultaneous planar velocity from that repaired stream. The frozen network measures how much neural information the repair changes. Preserve its implementation and weights.

Read `/workspace/CONTRACT.md` for the complete interface, scoring and resource limits. Run `python3 smoke.py` from `/workspace` for a one-frame interface check. It gives no estimate of decoding quality. Leave your changes in place. The evaluator runs offline on CPU.

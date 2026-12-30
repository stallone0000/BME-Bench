# Recover a segmented multi-echo MR scan

Four gradient echoes from the same slice have different sampling gaps. Water and fat contributions can cancel, the signal decays, and local off-resonance rotates its phase. Readout phase and position also drift across the train. Some acquired receiver samples contain interference.

Complete the conditional image and receiver extensions in `/workspace/sampling.py` and `/workspace/SAKE.py`. Recover the complex echoes and shot calibrations through the supplied reconstruction. Preserve fine structures and quantitative decay while matching reliable measurements.

Read `/workspace/CONTRACT.md` for the model, interfaces and scoring rules. Run `cd /workspace && python3 smoke.py` for an interface check. The evaluator imports the integrated modules directly on independent synthetic scans. Work offline on CPU and keep execution deterministic.

# Recover a segmented multi-coil MR acquisition

A scanner has returned incomplete complex spectra. The scan includes reference data, noisy navigators and several readout segments that disagree in phase. Some receiver samples also contain impulsive interference. The current reconstruction leaves aliasing, loses small structures and produces signal in air.

Complete the two extension regions in `/workspace/sampling.py` and `/workspace/SAKE.py`. Supply a conditional image estimate and calibrate the segmented readouts throughout the supplied reconstruction. The result must preserve fine features, recover missing complex coefficients and remain consistent with reliable measurements.

Read `/workspace/CONTRACT.md` for the acquisition convention, API, limits and scoring rules. Run `cd /workspace && python3 smoke.py` to check the interface. The smoke check makes no quality judgment. The evaluator invokes the integrated Python modules directly on independent synthetic scans. Work offline on CPU and keep the run deterministic.

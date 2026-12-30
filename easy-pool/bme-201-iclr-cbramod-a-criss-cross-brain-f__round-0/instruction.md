# Recover masked EEG responses from a calibrated array

An EEG telemetry device reports small changes in compressed reconstruction signals. Some electrode patches are unavailable. Eye and muscle activity also reaches the instrument, and a few readout lines are faulty across the whole set of trials. Recover the cortical responses and nuisance coefficients without changing the device calibration.

Work in `/workspace`. Complete the extension sections of `stripes.py` and `instrument.py`. The verifier calls these methods directly and tests both their sensitivities and their reconstruction performance. You can add Python helper modules. Keep the installed device and `bench.py` intact.

Read `CONTRACT.md` for units, interfaces, admissible signals, scoring and limits. Run `python3 smoke.py` for a small interface check. Submit your changes in the workspace. Everything must run deterministically offline on CPU. The recordings are synthetic engineering phantoms.

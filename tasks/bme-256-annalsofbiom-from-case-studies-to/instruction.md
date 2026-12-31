# Recover pulsatile aortic flow for boundary loading

A time-resolved phase-contrast imaging pipeline is losing fast eccentric jets and reporting unstable near-wall reversals. You have two synchronized velocity encodings of the same aortic segment. Repair the velocity reconstruction in `/workspace/utils_registered.py` so the registered fields preserve both bulk transport and local hemodynamics across the cardiac cycle.

Read `/workspace/CONTRACT.md` for the exact interface, measurement conventions, invariants and quantitative gates. The driver supplies decoded, registered measurements with initial background correction. The current single-acquisition reconstruction is a starting point. Work offline in the existing numerical pipeline. Only your modified velocity module is submitted. Run `python3 smoke.py` for a basic interface check.

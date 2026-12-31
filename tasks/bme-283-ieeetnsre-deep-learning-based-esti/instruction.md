# Recover bilateral loading from a wearable gait recorder

A walking lab has moved its force estimator to three independent wearable devices. Short laboratory walks look good. In field walks the packets wander in time and the frozen estimator sometimes transfers weight to the wrong foot or distorts the loading rate. There are no field force plates.

Repair the recorder in `/workspace`. Implement `synchronize` in `frames.py` and `reconstruct` in `gait.py`. Use the calibration walk supplied with each recording. The existing instrument rotates sensor vectors, applies your time maps, runs a frozen sequence model, and applies your force corrections. Preserve that path. Only those two function regions are submitted.

Read `CONTRACT.md` for the units, boundaries, permitted changes and scoring rules. Your implementation must work offline and deterministically on CPU. Run `python3 smoke.py` for a basic interface check. The check does not assess accuracy. Leave your edits in place.

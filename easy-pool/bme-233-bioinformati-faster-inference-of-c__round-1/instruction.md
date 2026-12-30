# Restore the recurrent spectrum cache

A demographic inference service reuses a finite-sample, two-population exchange block across cycles separated by admixture pulses. Its compact cache has to preserve the predicted amount of segregating variation and its sensitivities for every ancestral count. Lookup errors can propagate through both inherited variation and the mutation spectrum from earlier cycles.

Work in `/workspace`. Implement `lift_cm` in `sfs/migration.py` and `pack` in `sfs/lift.py`. Use the supplied operators and the existing `sfs.evaluate` interface. Only the two edited modules are submitted.

Read `CONTRACT.md` for the scientific model, clocks, calibration, conservation, replay and grading rules. The service needs accurate uncompressed responses and a single reusable cache. All five response channels have pooled and panel-specific limits.

Run `python3 -B smoke.py` for a shape and type check. Work offline on CPU with the installed Python stack.

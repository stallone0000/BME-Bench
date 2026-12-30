# Restore the recurrent spectrum cache

A demographic inference service reuses a two-population exchange interval separated by admixture pulses. It needs to resolve how a size shift in one group of intervals interacts with a migration shift in another. Earlier mutations pass through later exchange events and affect the normalized spectrum at sampling.

Implement `lift_cm` in `/workspace/sfs/migration.py` and `pack` in `/workspace/sfs/lift.py`. Keep the supplied operators and `sfs.evaluate` interface intact. Only the two edited modules are submitted.

Read `CONTRACT.md` for the model, boundary and calibration requirements, replay definitions, and the five per-history and pooled error limits. Work offline on CPU with the installed Python stack. Run `python3 -B smoke.py` for a shape and type check.

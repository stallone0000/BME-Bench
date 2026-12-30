# Restore the two-population spectrum cache

A demographic inference service repeatedly queries individual allele-count cells and their responses to changes in population size and gene flow. Two modules are missing from its finite-sample event engine. Restore the continuous exchange calculation and the compact representation used to reuse it across likelihood queries.

Work in `/workspace`. Implement `lift_cm` in `sfs/migration.py` and `pack` in `sfs/lift.py`. Only these two Python files are submitted. The supplied operator builder and `sfs.evaluate` are part of the service. Keep their interfaces and use the supplied factors.

Read `CONTRACT.md` for the clocks, count conventions, accuracy requirements, cache format and grading rules. The service needs accurate uncompressed responses as well as a small cache with consistent first derivatives. A good average fit can still lose an important sparse observation. Each response channel has both a pooled and a worst-history limit.

Run `python3 -B smoke.py` for a shape and type check. It does not assess numerical quality. Work offline on CPU with the installed Python stack.

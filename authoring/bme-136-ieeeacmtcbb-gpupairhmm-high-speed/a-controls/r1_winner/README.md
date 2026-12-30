# Recovered submission

`../../recover-r1.py` reconstructs the two submitted files from successful writes to the archived starter in trajectory steps 10, 14, 28, 36, 47, 59, 66 and 71. The source trajectory SHA-256 is `060fad013fc22eaa734c84309fa30c917bc4b691d4bd3bfd278744913e43ddc0`. There was no workspace snapshot in the job artifacts.

* `tuningconfigs.hpp` SHA-256 `4945158aba267929cfa36aafd0c98f2e3cb85bca043c5548ff14ff3a64b076f7`
* `pairhmm_kernels.cuh` SHA-256 `4868ce0643cd0532ac265629f4bbbf9fec08e8a13c16a001b3bbc49dfbbf4cce`

`../../r1-identity.py` independently reconstructs the 12 regime vectors and pooled vector using the old cost definitions. It asserts all 78 numerators and denominators equal the archived verifier data. See `../../r2-verify/identity.log`.

`install.py` injects the original three editable regions and asserts byte equality. The surrounding launch and cache interface are the current fixed driver. The original default-constructed plan retains exact hits and never requests partial restarts. `../r1_with_resume` is a separate adapted control.

# Resolve reciprocal copy-number changes

Two daughter cells were measured after an unstable division. You have the repaired parent genome as an oriented interval graph, uncertain phase labels and noisy paired dosage assays. Recover the distribution of bridge rupture sites and directions, the segregation of acentric derivatives and the phase of each assayed chromosome. Preserve the reciprocal copy budget between daughters.

Implement `infer` in `/workspace/genome.cpp` using the existing C++ genome engine. Only this translation unit is submitted. The verifier rebuilds the driver and graph code, constructs each derivative genome and calls your function on it. Provide probabilities for every requested outcome, including plausible alternatives in weakly measured regions.

Read `/workspace/CONTRACT.md` for the physical model, interface, bounds and quantitative acceptance criteria. Run `python3 smoke.py` in the workspace for a build and shape check. The example provides no accuracy feedback.

# Recover a molecular trajectory ensemble under instrument drift

A masked ligand reconstruction service receives endpoint coordinates and atom-type fractions in scan order. A change in detector response can mimic a different atom or a different trajectory. Interleaved standards have missing and contaminated channels. Time-averaged distance restraints and noisy first-contact measurements come from independent instruments.

Complete the two methods at the end of `/workspace/core/models/model.py`. Estimate the joint trajectory and atom occupancies and the bond probabilities that a calibrated acquisition would yield. A downstream pocket analysis can retain just eight equally weighted, physically admissible histories. Both outputs must preserve geometry, atom types, connectivity, contacts and first-hit dynamics.

Read `/workspace/CONTRACT.md` for the observation model, interface, invariants and grading limits. Local CPU helpers are allowed. Leave the workspace runnable offline. Run `python3 smoke.py` for an interface check.

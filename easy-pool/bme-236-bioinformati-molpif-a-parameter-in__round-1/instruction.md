# Reconstruct a restrained molecular trajectory ensemble

A ligand reconstruction service receives an unordered noisy endpoint cloud, time-averaged distance restraints and imperfect first-contact reports. Several torsional histories fit the same scaffold. Each observed row tracks one unknown atom through all four exposures. A downstream pocket analysis can retain only eight equally weighted, chemically intact histories.

Complete the two methods at the end of `/workspace/core/models/model.py`. Recover joint trajectory and atom occupancies and a covalent bond probability map, then compress the posterior into eight admissible trajectories. Preserve endpoint positions, atom types, connectivity, receptor contacts and the type-resolved distribution of first contact simultaneously.

Read `/workspace/CONTRACT.md` for the law, interface, invariants and acceptance limits. Local helpers including compiled CPU code are allowed. Leave the workspace runnable offline. Use `python3 smoke.py` for an interface check.

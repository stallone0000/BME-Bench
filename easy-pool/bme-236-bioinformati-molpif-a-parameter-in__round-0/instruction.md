# Recover an ensemble for a partially observed ligand

A molecular reconstruction service receives a fixed scaffold and a noisy, unordered cloud for its missing atoms. Each cloud point couples a position to an uncertain element and aromaticity assignment. Several torsional poses fit the scaffold. The downstream pocket analysis can retain just eight equally weighted, chemically intact completions per cloud.

Complete the two methods at the end of `/workspace/core/models/model.py`. Recover the conditional atom occupancies and bond map for auditing, then return the eight completions. Preserve uncertainty in local coordinates, atom identities, connectivity and receptor contacts simultaneously. Each completion must preserve the anchored scaffold and the entire ligand graph.

Read `/workspace/CONTRACT.md` for the observation law, interface, invariants and all acceptance limits. You can add local helpers, including compiled CPU code. Leave a runnable implementation in the workspace. The verifier calls the model directly, offline. Run `python3 smoke.py` for an interface check only.

# Reconstruct paired laboratory trajectories as assays arrive

A simulated ward releases results in batches. The analyzer pools specimens, retains fluid between draws and splits paired samples between two ports. Both ports use the same calibration bridges. Infer the hidden changes to three lab rates and the instrument settings. Commit each batch before the next release. Earlier decisions affect every later forecast.

Implement `LabModel.reconstruct` and `LabModel.simulate` inside the extension in `/workspace/model.py`. You may add local Python modules. Use the supplied frozen model to generate the committed course and a second course with selected changes withheld. The study scores changes between visits, direct and indirect lab errors, branch contrast and calibration error, both overall and within each regime.

Read `/workspace/CONTRACT.md` for the interface, numerical definitions, limits and execution rules. Run `python3 smoke.py` from `/workspace` for a small interface check. Leave your implementation there for automatic CPU evaluation. All subjects and interventions are synthetic and intended only for simulator research.

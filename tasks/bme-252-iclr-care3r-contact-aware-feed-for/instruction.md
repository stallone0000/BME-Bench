# Recover surgical knife clearance

A reconstruction lab needs metric targets for endoscopic dissection clips. A small depth error on a shiny knife can turn a hover into apparent contact. The stereo estimate also drifts differently on the blade and on tissue. Side-camera measurements can disappear or admit multiple geometrically plausible placements.

Extend the supplied offline geometry pipeline in `/workspace`. Estimate the moving tissue patch and reconstruct the blade from tip to shaft. Your output must preserve instrument shape, track rapid changes of clearance and avoid dangerous reversals of contact and hover. Each clip is a separate experiment. This is a calibrated phantom study, with no force or clinical decision output.

Implement `restore` in the editable part of `prepare.py` and `profile` in `fusion.py`. Keep the existing projection and target-generation path intact. The evaluator imports the pipeline directly. Read `CONTRACT.md` for coordinates, interfaces, physical limits and all scoring rules. Use `python3 smoke.py` to check the interface. That check measures no reconstruction accuracy.

Work offline and deterministically on CPU. Leave the completed modules in the workspace.

Recover a full cardiac cycle of left atrial wall motion from noisy directional tracks on a triangulated surface. The chamber has already been segmented and registered to a population atlas. Local tracking can lose tangential motion, drift across acquisitions or fail just where regional deformation is abnormal. The downstream study needs physically consistent surface strains and regional deviations from the atlas.

Work in `/workspace`. Implement the motion reconstruction and repair the strain conversion in `register_to_atlas.py`. The existing surface pipeline calls both functions. Preserve its geometry and statistics modules. You may add local helpers.

Read `CONTRACT.md` for the observation model, units, interfaces, physical constraints and scoring rules. Run `python3 smoke.py` to check the interface. The smoke case measures no accuracy. Verification is offline, CPU-only and deterministic. All five pooled limits, every regime limit and every physical check must pass.

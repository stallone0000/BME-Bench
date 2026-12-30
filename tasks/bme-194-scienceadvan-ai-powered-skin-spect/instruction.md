Repair the front end of a frozen hyperspectral palm-imaging pipeline. A split-arm line scanner crosses a deoxygenating phantom and scans back as the tissue stretches. The return filter drifts, three monitors share a colour bias and both detector charge and delayed light survive the turnaround. Recover the specimen illumination and two native tissue maps at the endpoints of the programmed exposure. The maps must conserve total haemoglobin at each pixel.

Work in `/workspace`. Implement `DataPath.estimate_gain` and `ParameterImages.recover` in their existing modules. Local helpers are allowed. The rest of the pipeline is fixed. Read `CONTRACT.md` for the acquisition equations, physical invariants and all acceptance limits. Run `python3 smoke.py` to check ingestion and `python3 smoke.py --solve` to check the interface.

This offline CPU task uses synthetic optical phantoms and a frozen image encoder. It requires no training or clinical decisions.

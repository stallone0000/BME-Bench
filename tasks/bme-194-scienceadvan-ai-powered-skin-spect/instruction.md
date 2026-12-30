Repair the front end of a frozen hyperspectral palm-imaging pipeline. A line scanner crosses a deoxygenating optical phantom and immediately scans back. The tissue shifts on the return pass. Stored charge from earlier exposures persists in later columns, and three lamp monitors share a colour bias. Recover the specimen illumination and both endpoint tissue maps in the original coordinates. The endpoint maps must conserve total haemoglobin at each pixel.

Work in `/workspace`. Implement `DataPath.estimate_gain` and `ParameterImages.recover` in their existing modules. Local helpers are allowed. The rest of the pipeline is fixed. Read `CONTRACT.md` for the acquisition equations, physical invariants and all acceptance limits. Run `python3 smoke.py` to check ingestion and `python3 smoke.py --solve` to check the interface.

This offline CPU task uses synthetic optical phantoms and a frozen image encoder. It requires no training or clinical decisions.

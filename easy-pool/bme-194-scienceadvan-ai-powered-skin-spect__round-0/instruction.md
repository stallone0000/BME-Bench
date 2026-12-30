Repair the hyperspectral front end of a frozen palm-imaging pipeline. The instrument scans a line at a time. Its illumination changes during the sweep, its spatial response depends on wavelength, and some detector readings are unreliable. Recover the illumination and native tissue fields from a single scan with its calibration records. Small spectral errors can hide a vessel or shift the image encoder’s response even when the mean spectrum looks right.

Work in `/workspace`. Implement `DataPath.estimate_gain` and `ParameterImages.recover` in their existing modules. You may add local helpers. The remaining pipeline is fixed. Read `CONTRACT.md` for the measurement definitions, output constraints, six error metrics, and acceptance limits. Use `python3 smoke.py` to check ingestion and `python3 smoke.py --solve` to check your interface.

The test is offline and CPU-only. It uses synthetic optical phantoms and a frozen image model. No training or clinical decision is requested.

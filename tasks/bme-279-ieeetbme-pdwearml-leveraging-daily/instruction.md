Repair the wrist accelerometer feature pipeline in `/workspace`. Three supervised activities share one wrist mounting. Two mechanical vibrations sweep through the tremor band. Both change direction as grip and load change, and their overtones can disappear independently. Strong rhythms can persist while the tremor source is quiet.

Extend `utils_watch.py` and `activity_combination_loader.py` to recover **sample-aligned three-axis tremor acceleration** for all three activities. Keep the supplied extraction and fusion path. Downstream analyses use the signed waveform, active amplitude and direction, quiet intervals, periodicity during transitions and axis-specific spectra. The target is a research signal from a simulated physical phantom. No diagnosis or severity label is requested.

Read `/workspace/CONTRACT.md` for the sensor conventions, interface, readouts and acceptance limits. Work offline on CPU. Run `python3 smoke.py` in `/workspace` for a shortened shape and finiteness check.

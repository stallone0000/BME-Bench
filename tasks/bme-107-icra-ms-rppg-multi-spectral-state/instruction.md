# Restore a dual-camera pulse monitor

A calibrated optical bench is replaying pulsatile flow under changing illumination and motion. Its visible and near-infrared cameras have separate exposure histories. Recover the signed, time-aligned pulse in each of four vascular regions and estimate the changing common cardiac rate. The restored measurements must also preserve the response of the installed waveform reader.

Work in `/workspace`. Complete `loader.restore` and `reader.Reader.rate` in the supplied code. Keep the calibrated instrument intact. You may add helper modules. Read `CONTRACT.md` for the acquisition geometry, units, integration boundaries, and all acceptance criteria. Use `python3 smoke.py` for an interface check.

The evaluation runs offline on CPU. It measures regional waveform fidelity, pulse dynamics, instrument response and rate tracking on paired phantom scans. All pooled and individual regime limits apply. Only synthetic bench measurements are in scope.

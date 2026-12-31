# Restore a damaged EEG archive

An EEG recorder stores one-second electrode packets and a separate, compressed representation of the whole recording. The raw archive has synchronized gaps across multiple leads. The backup is noisy and can contain isolated gross errors. The supplied decoder also disagrees with the recorder firmware on some index and padding conventions.

Repair the encoder in `/workspace/recorder.py` and implement `Recorder.recover` there. Preserve measured samples, reconstruct missing potentials in the original montage and return the telemetry implied by the completed recording. The downstream review needs both temporal detail and reliable spatial contrasts. A smooth trace alone can conceal substantial errors.

Read `/workspace/CONTRACT.md` for the calibration, firmware semantics, interface and acceptance limits. Work offline on CPU. You may add helper modules in the workspace. Run `python3 smoke.py` there for an interface check. It does not estimate recovery quality.

This is a synthetic signal-recovery exercise. The output is unsuitable for patient care.

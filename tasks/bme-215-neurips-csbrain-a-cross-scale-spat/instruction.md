# Resynchronize a damaged EEG archive

An EEG recorder writes one-second electrode traces and an independent summary from a fixed neural encoder. After a storage fault, whole groups of leads are absent. The surviving traces have lost their gain settings and the start positions of two circular buffers. The summary has its own drifting calibration and intermittent corruption. Both paths describe the same recording.

Repair the firmware conventions in `/workspace/recorder.py` and implement `Recorder.recover` there. Return the synchronized, average-referenced EEG and the clean telemetry implied by it. The review system needs faithful surviving traces, recovered activity inside gaps, spectral and temporal detail, and accurate bipolar contrasts.

Read `/workspace/CONTRACT.md` for the complete interface and acceptance rules. Work offline on CPU. You may add helper modules in the workspace. Run `python3 smoke.py` there for an interface check only.

This is a synthetic instrument test. The output is unsuitable for patient care.

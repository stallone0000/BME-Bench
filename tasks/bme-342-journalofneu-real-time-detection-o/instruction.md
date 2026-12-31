# A speech gate for a cortical recording system

An implanted two-grid recorder has no microphone during calibration or replay. Your decoder must recover a calibration speech mask from neural activity alone and gate a downstream communication device every 10 ms on a different recording. The contact layout transfers between recordings. The background and motor interference can change.

Complete the editable section of `/workspace/local/clustering.py`. The supplied acquisition pipeline processes synthetic voltages and the session code assembles past context. Your work must integrate with that code. A standalone program has no entry point in the evaluation.

Read `/workspace/CONTRACT.md` for timing, output types, interlocks and all scoring limits. Run `python3 smoke.py` in `/workspace` for a minimal interface check. It provides no accuracy feedback. Keep the system deterministic, offline and CPU-only. This is a research simulation, with no connection to an implanted device.

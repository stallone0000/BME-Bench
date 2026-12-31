# Recover a wearable auditory EEG stream

A research hearing interface receives scalp voltages from four asynchronous electrode banks. The headstage changes gain and switches between two reference paths without logging either setting. Contact loss and electrolyte bridges change both the neural signal and the amount of motion pickup. Telemetry gaps can hide the start of a fault. The instrument needs contact confidence on the observation clock and eight cortical traces with uncertainty on the source clock.

Implement `restore` and `propagate` in `DualBlock` below the edit marker in `/workspace/circuit.py`. You may add local Python helpers. Keep the existing instrument and `receive.py` intact. The verifier calls your receiver and evaluates the returned histories through an independent copy of the supplied spiking circuit.

Read `/workspace/CONTRACT.md` for the acquisition model, interface, compute limits and scoring. Run `python3 smoke.py` in `/workspace` for a small interface check. Work offline on CPU. All recordings are synthetic. No training data or checkpoints are required.

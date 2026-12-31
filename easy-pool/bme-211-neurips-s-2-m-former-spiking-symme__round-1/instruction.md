# Recover a wearable auditory EEG stream

A research hearing interface receives four unsynchronized banks of scalp voltages. Intermittent contact loss and electrolyte bridges disturb the spatial patterns. The front end has lost its gain telemetry. Bank references pick up motion with an unknown sensitivity at each electrode. Packet timing, gain changes and pickup can all distort the spectral information reaching the decoder. The instrument needs contact confidence, eight reconstructed cortical traces and an estimate of how uncertainty affects its spike activity.

Complete the receiver inside `DualBlock` in `/workspace/circuit.py`. Implement both `restore` and `propagate` below the edit marker. You may add local helpers. Keep the existing instrument and `receive.py` intact. The verifier uses your receiver and evaluates its histories through an independent instance of the supplied circuit.

Read `/workspace/CONTRACT.md` for the acquisition model, output restrictions and six losses. Run `python3 smoke.py` in `/workspace` for a small interface check. Work offline on CPU. The benchmark uses synthetic signals and evaluates decoder fidelity and contact monitoring. No training data or checkpoints are required.

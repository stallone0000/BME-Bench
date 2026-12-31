# Recover motor rhythms under changing cap contact

A wearable EEG cap can change contact just as a motor response begins. Conductive bridges mix neighboring electrodes, the reference picks up interference, and the acquisition program can change the apparent amplitude of an entire frequency band. A downstream analysis needs the resting profile, the timing and lateralization of suppression, and reliable estimates during weak responses.

Implement the observation stage of the existing adapter below the editable marker in `/workspace/model.py`. You receive waveforms with embedded contact telemetry, individual lead fields and a separate calibration cohort. The fixed deployment module consumes your observation grid, subject prior and log precision. Only its decoded outputs are scored.

Read `/workspace/CONTRACT.md` for the recording model, interface and acceptance criteria. Run `python3 smoke.py` in the workspace for an interface check. Work offline on CPU and leave the fixed deployment path intact.

This is a synthetic signal recovery experiment for research. No clinical interpretation is intended.

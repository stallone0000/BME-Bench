# Recover rapid-pair scalp responses

A stimulus recorder captures two closely spaced events in each EEG epoch. Their evoked responses overlap. The laboratory needs both single-event waveforms in physical units, along with an estimate of whether each event was a target. Simply cutting out two windows carries the other response into each measurement.

Extend the existing pipeline in `/workspace/layers/ERP_Feature.py` and `/workspace/models/ERPFeatures.py`. Implement the two extension points below the indicated markers. The pipeline passes the recovered events through its existing per-channel analysis before your probability readout. A labeled library from separate recordings and unpaired background epochs are available for each recording block.

Read `/workspace/CONTRACT.md` for the signal conventions, interface, error measures and acceptance limits. Preserve the fixed code. Work offline on CPU. Run `cd /workspace && python3 smoke.py` for a small interface check. It does not measure reconstruction quality. The deliverable is the edited source in those two files. No prediction files or separate command-line program are needed.

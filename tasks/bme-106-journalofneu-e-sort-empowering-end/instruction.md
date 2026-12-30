# Recover unit identities on a moving extracellular probe

A recording system retains short multichannel clips around candidate spikes. A few labeled examples at the start of each session identify the neurons. Later the probe can move, several cells can fire together, and electrical artifacts can trigger the recorder. The downstream analysis needs both representative waveforms and precise spike trains for those same neurons.

Complete the calibration stage in `/workspace/dataset.py` and the session-specific readout in `/workspace/model.py`. Edit below the marked lines. The acquisition network and event decoder are fixed. Only the two integrated stages run during grading.

Read `/workspace/CONTRACT.md` for the data layout, scoring rules and hard limits. You can run `cd /workspace && python3 smoke.py` to check the interfaces once implemented. Leave your solution in the workspace.

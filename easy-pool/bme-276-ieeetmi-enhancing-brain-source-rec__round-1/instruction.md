# Reconstruct evoked brain currents after a recording interruption

An EEG research system records a series of evoked responses. The recording resumes after a cable reconnection, but the log has lost the boundary. The channel calibration and the spatial pattern of electrical pickup both change. Reference fluctuations and brief local contact faults further obscure the response. Recover the signed three-component neural current at every candidate site for each event, in the original head frame.

Extend the existing volumetric engine in `/workspace/EEG_forward_model.py` and `/workspace/unet.py` below their edit markers. Both stages must contribute. Preserve row order. The complete recording is available for offline CPU inference.

Read `/workspace/CONTRACT.md` for the interface, acquisition model, validity rules and quantitative limits. Run `python3 smoke.py` in the workspace for a small interface check on arbitrary tensors. Leave the implementation in the two modules.

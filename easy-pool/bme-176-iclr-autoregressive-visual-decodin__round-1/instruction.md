# Decode the attended image during rapid visual presentation

Two images recur in a stream of unrelated flashes. Only one is attended. The event logger kept the display sequence and its scheduling law but lost the association between images and slots. A vivid reconstruction of the other recurring image is a false attribution.

Complete the decoder in `/workspace`. Implement `infer` in `inverse.py` and `VAREEG.render` below the marker in `models/var_eeg.py`. The instrument releases an initial estimate after four EEG runs and a final result after six. Recover the event probabilities, conditional visual coordinates and four cumulative contrast maps using the supplied calibration.

Read `CONTRACT.md` for the two deadlines, acquisition model, interfaces and six error budgets. Run `python3 smoke.py` for a minimal interface check. This is a simulated research instrument. All required CPU libraries and model parameters are local.

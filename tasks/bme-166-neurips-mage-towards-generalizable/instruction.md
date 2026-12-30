# Restore streaming EEG from a two-radio scalp recorder

One radio loses bursts of standardized potentials. The other encodes a compressed waveform with a shared active reference. Its timing and electrode loading change during the recording, and the precision packets can arrive out of order. Restore each four-second epoch before the next arrives. Preserve the measured samples, bipolar waveform shape, rhythms, local peaks and frozen encoder response.

Implement `MultiScalePatchEmbedding.recover` below the receiver marker in `/workspace/backbone.py`. You may add local Python helpers. The verifier calls this method on the installed instrument. Read `/workspace/CONTRACT.md` for the full measurement model and evaluation rules. Run `python3 smoke.py` for one interface check. All dependencies are local.

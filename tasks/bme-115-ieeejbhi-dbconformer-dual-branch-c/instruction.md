Restore the live input path of a wearable motor-imagery EEG monitor in `/workspace`. Conductive bridges mix neighboring contacts, sampling delay distorts the calibration tones, and a gain controller responds to both neural activity and interference. The calibration drive stops between cap resets. Signal loss continues even when the drive is off.

Implement reconstruction and chronological normalization in `alignment.py`. Extend `Monitor.forward` in `decoder.py` to expose the temporal states, electrode weights and logits of the existing calibrated network. Each four-second result must be committed before the next packet arrives. A cap reset changes the electronics while the subject's alignment history continues.

Read `/workspace/CONTRACT.md` for the acquisition equations, interfaces, invariants and scoring limits. Run `python3 smoke.py` for a small interface check. Leave your working source in place for the offline CPU verifier.

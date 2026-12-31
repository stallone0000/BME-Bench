# Recover motor rhythms across recording sessions

A wearable EEG system needs to separate short motor responses from a subject's resting rhythm profile. The same cap can record a genuine suppression, changing electrode contact and spatially overlapping muscle activity during one trial. A downstream analysis uses both the lateralization and the timing of the recovered response.

Implement the observation stage of the existing adapter in `/workspace/model.py`. Work below the editable marker. You may add helper modules in the workspace. Your code receives electrode waveforms, individual field maps and a separate calibration cohort. The deployed module consumes your observation grid, subject prior and reliability estimates. Its two posterior outputs are scored together.

Read `/workspace/CONTRACT.md` for the recording model, interface and acceptance tests. Run `python3 smoke.py` in the workspace for a small interface check. Work offline on CPU. Leave the fixed deployment path intact. Only the integrated adapter is evaluated.

This is a synthetic signal recovery experiment for research. No clinical interpretation is intended.

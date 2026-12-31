# Recover mobile EEG across unreported montage changes

A wearable recorder can switch among three bipolar montages after a contact fault. Its route indicator is unreliable. The switch changes the baseline response and mains pickup, and may reset the burst clock. The amplifier clips large excursions. Even disconnected electrodes retain charge.

Extend the supplied geometry and encoder modules in `/workspace/eeg`. Commit a clean scalp ensemble on the original grid and probability distributions for burst timing and physical contact location at the end of each 50 ms packet. The assembled stream must preserve masked encoder features, spectral relationships and power uncertainty.

Read `/workspace/CONTRACT.md` for the acquisition law, interface and limits. Work offline on CPU. Run `python3 /workspace/smoke.py` for a single interface check. The verifier calls the edited methods directly.

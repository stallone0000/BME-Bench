# Restore a mobile EEG stream during cap motion

An EEG recorder delivers a full bank of bipolar leads and a second bank of short bursts with missing start markers. When the cap moves, the electrode locations and cable pickup change together. The front end retains electrode charge even through dropped samples and montage changes.

Extend the supplied geometry and encoder modules in `/workspace/eeg`. At each packet deadline, return a clean scalp ensemble on the original head grid and probability distributions for burst timing and faulty contact. Each packet is final. The assembled stream must preserve masked encoder features, spectral relationships and power uncertainty.

Read `/workspace/CONTRACT.md` for the acquisition law, API and scoring limits. Work offline on CPU. Run `python3 /workspace/smoke.py` for a single interface check. The verifier calls the edited methods directly.

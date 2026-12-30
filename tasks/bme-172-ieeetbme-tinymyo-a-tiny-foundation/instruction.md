# Recover forearm EMG from a damaged wearable link

A forearm band records short multichannel contractions. Some electrodes lose contact before encoding. The radio then drops entire packets, sometimes across the whole array. A separate stream carries noisy measurements of the device's contextual reconstruction. Movement and electrical pickup reach both streams.

Extend the supplied receiver in `/workspace/receiver.py`. For each window, estimate the five muscle generators and two nuisance traces. Preserve both the waveform and local activation of the muscle component, including where the raw packets are gone. The receiver must also explain the companion stream using the actual onboard model within a fixed inference budget.

Read `/workspace/CONTRACT.md` for the full calibration, interface, physical constraints and scoring rules. Work offline on CPU. The frozen device and its coefficients are provided. Run `python3 smoke.py` for an interface check.

# Recover tissue composition from transmission scans

Extend the relaxation-parameter library in `/workspace` to reconstruct two material fractions in an ultrasound phantom. The scanner reports frequency-resolved insertion loss and phase delay. Both depend on the same tissue mixture. Instrument drift, multipath, missing observations and phase slips can resemble tissue changes. Your reconstruction must resolve inclusions without inventing detail in the background or assigning an inclusion to the wrong material.

Read `/workspace/CONTRACT.md` for the measurement conventions, extension interface, scoring and limits. Append your implementation of `invert` and any helpers to `/workspace/relaxation_parameters.py`. Keep the existing library intact. The grader uses its calibrated spectral responses on every scan and checks predictions at additional angles and frequencies.

Run `cd /workspace && python3 smoke.py` for a small interface check. It does not test accuracy. Work offline on CPU. Submit deterministic code that handles each scan independently. No patient data, external files or training set are required.

A thoracic oncology registry is migrating a frozen survival service. Two processing versions ran side by side. Their tags are missing and each export batch used different normalization settings. A large clinical, planning CT or biopsy slide descriptor may be a genuine focal finding or a failed extraction. Some imaging streams never arrived.

Complete the measurement transfer and site calibration in `/workspace/survival.py`. The service must preserve the original observation mask. The audit checks ordinary readings, recovery of extraction faults, retention of focal findings, survival curves and the effect of withdrawing each stream.

Keep `backbone.py` unchanged. Read `/workspace/CONTRACT.md` for all interfaces, limits and scoring. The optional `python3 smoke.py` exercises only the interface. All data are synthetic and intended for offline engineering evaluation.

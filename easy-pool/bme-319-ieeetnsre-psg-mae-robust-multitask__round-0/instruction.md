A sleep recorder alternates five biosignals between two acquisition banks. Both pick up interference, with different transfer paths and changing contact. A monitor on each bank records the disturbance. You have no clean calibration segment.

Repair the shared encoder in `/workspace/model/PSG_Encoder.py` to recover the clean, time-aligned polysomnogram through the installed patch decoder. Preserve cortical and eye activity, chin bursts, airflow attenuation and the relationships between simultaneous and displaced patches. A reconstruction that suppresses genuine physiology along with pickup can fail even if it looks smooth.

Read `/workspace/CONTRACT.md` for the sensor model, editable boundary, output layout, metrics and hard limits. Work offline on CPU. The verifier calls your encoder directly. There is no separate command-line submission. Run `python3 smoke.py` in `/workspace` for an interface check only.

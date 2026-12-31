A portable sleep recorder switches five biosignals between two acquisition banks. Both monitors pick up electrical interference. An intermittent disturbance on the common return reaches the signal inputs without appearing on either monitor. Switching can even reverse its polarity on a lead. The transmitter shares a limited word budget across all leads.

Repair the shared encoder in `/workspace/model/PSG_Encoder.py` to recover the time-aligned polysomnogram through the installed patch decoder. Preserve cortical and eye activity, chin bursts, airflow attenuation and the relationships between simultaneous and displaced patches. The verifier calls the encoder directly.

Read `/workspace/CONTRACT.md` for the sensor domain, editable boundary, telemetry budget and scoring rules. Work offline on CPU. Run `python3 smoke.py` in `/workspace` for an interface check only.

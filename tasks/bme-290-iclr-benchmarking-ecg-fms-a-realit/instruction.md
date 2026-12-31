# Keep a twelve-lead ECG interpretable through acquisition faults

A recording system supplies a subject-specific lead field and an independent beat clock. On the monitoring branch, baseline motion, muscle activity, electrode transients and data loss distort the ECG. A frozen measurement network trained on clean signals is sensitive to those distortions. It also responds to genuine changes in morphology. Removing a broad complex or an elevated plateau can change the measurement as much as leaving the interference in place.

Implement the two missing methods in the existing data transform and dataset under `/workspace/clinical_ts/data`. Estimate the time-varying baseline vector and reconstruct the cardiac vector at every original sample. Preserve the coupled lead geometry, including at unobserved electrodes. Work offline on CPU. No training or network access is needed.

Read `/workspace/CONTRACT.md` for the signal conventions, permitted edits, evaluation and pass limits. Run `cd /workspace && python3 smoke.py` for an interface check. The verifier evaluates the installed code directly on independent synthetic records. Do not submit a separate executable or predictions file.

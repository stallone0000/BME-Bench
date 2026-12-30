# Recover a scalp recording from split-bank telemetry

A wearable EEG logger samples a changing set of bipolar leads. One acquisition bank lost the start markers for its short bursts. A loose contact may corrupt several leads at once, and eye movement can resemble slow neural activity.

Extend the existing geometry and encoder modules in `/workspace/eeg`. Recover a distribution of clean common-average scalp signals and report uncertainty about burst timing and contact faults. These recordings also feed a frozen representation pipeline. The predictions must preserve its masked token features, frequency relationships and power uncertainty across unseen electrode layouts.

Read `/workspace/CONTRACT.md` for the interface, acquisition law and all grading limits. Work offline on CPU. Run `python3 /workspace/smoke.py` for an interface check. The verifier calls the edited methods directly. No standalone program or precomputed output is used.

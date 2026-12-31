# Recover focal oscillations in intracranial recordings

An offline review system flags high-frequency energy on a depth contact. Common pickup, contact ringing and sharp transients can produce convincing triggers. Some genuine oscillations coincide with a focal spike. The trigger interval is too imprecise for component analysis.

Extend the existing detector and event review code in `/workspace`. For every retained trigger, estimate the probability of a genuine local oscillation and the conditional probability of an associated spike. Recover the time support and signed waveform of the local oscillation, even when uncertain about the trigger. Preserve the acquisition and runner code.

Read `CONTRACT.md` for the signal conventions, editable regions, output format and all scoring limits. Work offline on CPU. Run `python3 smoke.py` to check the interface. This is a synthetic signal-recovery benchmark for research. Its outputs are unsuitable for patient care.

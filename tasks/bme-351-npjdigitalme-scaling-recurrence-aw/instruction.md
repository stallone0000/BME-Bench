# Recover longitudinal charts after a clinical data migration

A receiving health system has partial assay panels and insurance codes from roughly a year of follow-up. Temporary multisystem illness, billing carry-forward and changes of assay lot make a first documentation hard to distinguish from a repeat. The downstream visit decoder is frozen. A single miscoded encounter can affect both the supervision given to later encounters and the scores for future complications.

Implement chart reconciliation in `/workspace/dataset.py` and history construction in `/workspace/model.py`. Represent each patient's uncertain record with a budget of six weighted histories. The same histories must preserve first documentation, sustained chart status, recurrence-weighted targets and two horizons of frozen-model scores. Extra Python helpers in the workspace are allowed.

Read `/workspace/CONTRACT.md` for the data, execution and evaluation rules. Run `python3 smoke.py` for an interface check. Work offline with the supplied decoder and CPU libraries. Leave the runner and fixed model intact. The records are synthetic and the exercise concerns documentation fidelity only.

# Recover a metabolic panel under shared assay error

A virtual ward study has incomplete laboratory panels, pooled specimens and several overlapping sources of calibration error. Recover the time course of hidden edits to three lab channels. Reconstruct both the original course and what the same simulator would have generated had some of those edits been withheld.

Extend the supplied model in `/workspace/model.py`. Implement both methods in its extension region. You may add helper modules. The frozen network and its weights define the study instrument. Scoring includes variation between edits, direct lab accuracy, changes in other labs, the contrast between branches and calibration accuracy. All five limits apply across the study and within each cohort.

Read `/workspace/CONTRACT.md` for the numerical definitions and execution rules. Run `python3 smoke.py` from `/workspace` to check your interface. Work offline on CPU. Leave your implementation in place for automatic evaluation.

All subjects and interventions are synthetic. This reconstruction exercise is for simulator research only.

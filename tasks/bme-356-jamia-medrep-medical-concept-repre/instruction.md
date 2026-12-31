# Transfer an inpatient code representation across hospitals

A receiving hospital uses local codes that a frozen clinical record model has never seen. Curators have paired concept families across the two hospitals and verified only a few individual variants. A false match can change a medication strength or put an assay in the wrong decile. The destination system needs probabilities for every variant so it can retain uncertainty in its embedding lookup.

Extend the two existing classes in `/workspace/embeddings.py` and `/workspace/graph_model.py`. Your implementation must work through the supplied representation pipeline. You may add Python helpers under `/workspace`. No network, external data or GPU is required.

Read `/workspace/CONTRACT.md` for the array conventions, permitted edits and scoring rules. From `/workspace`, run `python3 smoke.py` to check the interface. The smoke case has no quality targets. Leave the completed source files in place for the evaluator.

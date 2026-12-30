# Recover a cell-context regulatory network

A multiome core has an atlas of scalar gene-expression models. In a new cell population, a small subset of transcription factors and accessible regions changes its regulatory influence. RNA and chromatin records arrive in triplets. Barcode ambiguities persist across adjacent triplets, and a damaged library can corrupt a whole triplet. Expression agreement on the observed records can mask incorrect regulatory edges.

Extend the local atlas implementation in `/workspace/transfer.py` and the edge extractor in `/workspace/edges.py`. Recover one admissible first-layer adjustment per target and provide a signed, auditable allocation of the resulting response at four query profiles. The same adjustment must support transfer, binding, both edge classes and predictions on unseen profiles.

Read `/workspace/CONTRACT.md` for the observation law, interfaces, tolerances and scoring. Run `python3 smoke.py` in the workspace for a tiny interface check. Work offline on CPU. Leave both implementations in place for the evaluator to import.

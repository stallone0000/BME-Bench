# Recover regulatory edges during serial multiome acquisition

Two cell contexts share an atlas and a target-expression channel. The core alternates between contexts, but residual material in two successive stages changes the composition seen by the readout. A barcode change can also reset the sign of the instrument offset. The core needs a regulatory network for the incoming context at each release, while the measurement still reflects both contexts.

Extend the supplied atlas implementation in `/workspace/transfer.py` and edge extractor in `/workspace/edges.py`. Commit one first-layer adjustment per release and provide a signed allocation of its response at four paired profiles. The same adjustment must support binding, both edge classes, atlas transfer and expression on unseen profiles. Each commitment is final.

Read `/workspace/CONTRACT.md` for the observation law, interfaces, invariants and scoring. Work offline on CPU. Run `python3 smoke.py` in the workspace for a tiny interface check. Leave both implementations in place for import.

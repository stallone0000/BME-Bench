# Reconstruct a split-panel single-cell assay

A patterned culture was profiled in paired lanes. Two groups of genes were read separately, and each readout can lose lane registration for stretches of a run. A recorded row may combine material from two different cells. The transfer log also lost the mapping from cartridges to reagent lots.

Extend the supplied decoder in `/workspace/nnets.py` to recover joint lineage and response probabilities and the ambient RNA load for each **physical cell**. Your estimates drive reconstruction of unmeasured genes. Preserve real tissue boundaries even where the extracellular profile resembles an active response.

Read `/workspace/CONTRACT.md` for the assay, API, invariants, scoring and limits. Implement `Decoder.reconstruct` in place. You may add local Python modules. Use the frozen decoder and count head. Run `python3 smoke.py` for a small interface check. Work offline on CPU. This is an in silico reconstruction study.

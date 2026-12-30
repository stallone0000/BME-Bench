# Recover single-cell expression across a patterned tissue

A spatial RNA assay reports sparse counts on a partial gene panel. The cells come from a patterned culture where lineage patches and transcriptional responses can cross. Acquisition also moves through regions of changing extracellular RNA load. An apparent expression boundary could reflect any of these effects.

Extend the frozen decoder in `/workspace/nnets.py` to infer the joint cellular state distribution and the ambient RNA fraction for each cell. Your estimates drive reconstruction of unmeasured genes. Protect sharp biological transitions and keep weak responses distinguishable from contamination.

Read `/workspace/CONTRACT.md` for the assay, API, invariants, scoring rules and limits. Implement `Decoder.reconstruct` in place. You can add Python modules under `/workspace`. The supplied decoder and count head must participate in inference. Run `python3 smoke.py` for a small interface check. Work offline on CPU. This is an in silico reconstruction study only.

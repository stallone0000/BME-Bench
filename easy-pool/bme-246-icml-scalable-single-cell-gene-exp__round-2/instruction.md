# Recover physical cells from a split-panel assay

A patterned culture was profiled in two lanes. The instrument buffered two cycles at a time, and each gene band could lose both lane and cycle registration. Two capture buffers also used opposite index conventions. Neither the buffer log nor the cartridge wiring and lot map survived.

Extend the frozen decoder in `/workspace/nnets.py` to recover joint lineage and response probabilities and the ambient RNA fraction for each physical cell. Your estimates drive reconstruction of unmeasured genes, including at tissue boundaries and where the two readouts disagree.

Read `/workspace/CONTRACT.md` for the assay, interface, scoring and limits. Implement `Decoder.reconstruct` in place. You may add local Python modules. Use the supplied decoder and count head. Work offline on CPU. Run `python3 smoke.py` for a miniature interface check. This is an in silico reconstruction study.

Repair the quantitative analysis of paired primary and recurrent tumor sections in `/workspace`. Each laser-collected region represents a small cellular neighborhood. An apparent protein change can arise from a different mixture of cells, local expression, or a distorted instrument response. Weak measurements disappear preferentially, and some detected values include unrelated ion signal.

Extend the two library modules `coverage_qc.py` and `recovery.py` at their designated entry points. Estimate the instrument response across the entire retained assay and reconstruct the underlying log2 abundance at every site. The recovered map must preserve spatial organization and niche-specific changes between sections. Both estimates are evaluated against latent truth on independent synthetic tissue pairs.

Read `CONTRACT.md` for the data model, edit boundaries and scoring rules. Use `python3 smoke.py` for an interface check. The evaluation runs offline on CPU. Submit your edits in place.

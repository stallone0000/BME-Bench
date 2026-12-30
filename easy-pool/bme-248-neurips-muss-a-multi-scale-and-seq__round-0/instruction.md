# Reconstruct a spatial multiome from four sparse acquisitions

A tissue array has an indexed chromatin accessibility scan and three targeted RNA rounds. Each RNA round can view the tissue from a different orientation and offset. An apparently empty chromatin site may still contain a cell. Tissue boundaries, isolated cells, shared sample quality and assay-specific capture losses all affect the reconstruction.

Extend the frozen count encoder in `/workspace/encoder.py` by implementing `PanelGEXModel.reconstruct`. Use the supplied model to connect accessible peak programs to transcript rates. Recover the RNA frames, infer the distribution over cell states at each chromatin site, and estimate the probability of a state change across each neighboring pair. The grader also evaluates unmeasured transcript abundance implied by your state estimates.

Read `/workspace/CONTRACT.md` for measurement conventions, integration requirements, scores and limits. Work offline on CPU. Run `python3 smoke.py` in the workspace for a small interface check. The check gives no accuracy estimate. Leave the implementation in the workspace.

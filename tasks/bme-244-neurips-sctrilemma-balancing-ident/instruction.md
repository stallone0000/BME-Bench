A paired single-cell RNA study measures the response to a challenge. Each cell's lysate was split across two wells, each shared with another cell. The split ratios, RNA yields, bead lots and preservation labels are missing. A distorted well can look like a genuine change in both contributors.

Complete `PanelVAE.intervene` in `/workspace/panel/vae.py`. Recover the original cells' expression fractions and adjust the frozen posterior tokens within the memory budget. Preserve lineage and private state, limit technical displacement even for weak contributors, and retain expression and donor-specific responses in the shared readout.

Read `/workspace/CONTRACT.md` for the indexing, assay and scoring rules. Work offline on CPU. Run `python3 /workspace/smoke.py` for a small interface check.

A paired single-cell RNA panel was collected across donors and two conditions. Capture varies between sublibraries and between cells. Ambient RNA and missing molecules can mask real shifts in lineage composition and transcriptional state. A frozen model supplies both the comparison space and a gene-level reconstruction. Its two outputs must stay consistent.

Implement `PanelVAE.intervene` in `/workspace/panel/vae.py`. Given each unlabeled cohort and its assay controls, return corrected cellular fractions and a bounded adjustment to the model's latent memory. Retain genuine donor biology and condition effects while removing measurement bias. The verifier runs your intervention in the supplied model and scores both readouts on hidden simulated cohorts.

Read `/workspace/CONTRACT.md` for the interface, experimental design, invariants and scoring. Work offline on CPU. Run `python3 /workspace/smoke.py` for a shape check. The smoke check provides no accuracy feedback.

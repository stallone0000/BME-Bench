# Recover maturation trajectories in pooled single-cell panels

A longitudinal assay follows three lineages per well. At each visit the instrument reports pooled counts for a small marker panel. Changes in the fractions captured from each lineage can look like changes in expression. The paired reference profiles describe the endpoints of development, while the observed aliquots can enter the study partway through maturation.

Complete the three methods marked with `NotImplementedError` in `/workspace/network.py` and `/workspace/diffusion.py`. Use the frozen model to reconstruct a phase-indexed expression atlas and infer the state probabilities for each lineage and the capture probabilities for each visit. Your results must support accurate reconstruction of unmeasured transcripts as well as calibrated uncertainty about kinetics and capture.

Read `/workspace/CONTRACT.md` for the observation model, interface, constraints and scoring. Run `python3 smoke.py` from the workspace for a small interface check. Work offline on CPU. Leave the completed source in place.

# Compress paired single-cell diffusion profiles

A profiling service compares joint RNA and chromatin trajectories with two conditional runs. In each conditional run it holds one assay to its observed noise path and lets the other evolve. The service needs to preserve how much that intervention changes the inferred target, along with local sensitivities and decoded assay profiles.

One cell fits in the cache only if all noise levels, both attention directions and all three runs share the same sparse graph. Earlier updates change the inputs seen later. The cache is committed before the first update.

Implement `Profile.plan` in `/workspace/diffusion.py` and `Cell.sparse` in `/workspace/cell.py`. Read `/workspace/CONTRACT.md` for the complete replay and scoring rules. Work offline on CPU and leave the implementation in the workspace. Run `python3 smoke.py` for a small interface check.

# Compress paired single-cell trajectories

A profiling service repeatedly evaluates how transcript abundances and chromatin accessibility influence each other as noise changes. The dense residual block is accurate but its full interaction table is too large for the deployment cache. Each cell can retain only one sparse bipartite graph for the whole trajectory. Both directions must use the same edges. Calibration in one direction can therefore remove information needed in the other.

Extend the existing Python modules in `/workspace`. Implement `Profile.plan` in `diffusion.py` and `Cell.sparse` in `cell.py`. Preserve the paired updates, their local sensitivity to each query, and the assay profiles produced by the decoder. The service validates the sparse responses independently and scores the graph against the full block, including the worst cohort for each measure.

Read `CONTRACT.md` for the exact interfaces, budgets and grading rules. Run `python3 smoke.py` for a small interface check. Work offline on CPU. Leave your implementation in the workspace.

# Where should the next pair of trajectories start?

Two transmembrane helices can approach through different packing geometries. A simulation campaign has short local trajectories and a smaller set of launches followed to binding or separation. Some starting configurations are poorly sampled. Choosing new launches exclusively near a putative transition risks losing physically important configurations.

Extend the existing binary reaction-coordinate model and shooting-point selector in `/workspace/core/rcmodel.py` and `/workspace/core/selector.py`. Recover the association probability and equilibrium population of each interior configuration, then propose where to launch the next two trajectories. The proposal must favor informative splits while representing the reactive ensemble.

Read `/workspace/CONTRACT.md` for the observations, interfaces, physical assumptions, scoring and fixed code boundaries. Work offline on CPU. Run `python3 smoke.py` in `/workspace` for a shape check. The starter already passes that check. Only the two extension regions are submitted.

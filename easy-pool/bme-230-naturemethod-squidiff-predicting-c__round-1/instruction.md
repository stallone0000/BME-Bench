# Recover maturation trajectories from pooled transcript and pulse measurements

Three labeled lineages share a limited supply of medium in each well. Their maturation and the sampling valve can both change between visits. A pulse reader retains signal from the previous draw. During a reader handover, some pulse records lose their well labels. The volume meter and the transcript panel stay registered.

Complete the three methods marked with `NotImplementedError` in `/workspace/network.py` and `/workspace/diffusion.py`. Reconstruct the expression atlas with the frozen model and recover each lineage’s joint phase and activity probabilities and each well’s valve probabilities through time. Your estimates must account for the whole plate and reconcile with every metered volume.

Read `/workspace/CONTRACT.md` for the full assay law, interfaces, constraints and scoring. Work offline on CPU and leave the completed source in place. Run `python3 smoke.py` from the workspace for a small interface check.

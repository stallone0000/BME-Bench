# Reconstruct maturation across a perfusion cartridge change

Three labeled cell lineages occupy successive chambers of a recirculating well. The lineages share a finite supply of medium. A pooled transcript panel, a valve with residual signal and two separately registered pulse cartridges provide partial observations. A common balance and a continuity assay link the two parts of the record across wells.

Complete the three methods marked with `NotImplementedError` in `/workspace/network.py` and `/workspace/diffusion.py`. Reconstruct the expression atlas with the frozen model and report each lineage’s joint phase and activity distribution and each well’s valve distribution at every visit. Reconcile the entire plate with all individual and shared volume readings.

Read `/workspace/CONTRACT.md` for the assay law, interfaces, constraints and scoring. Work offline on CPU and leave the completed source in place. Run `python3 smoke.py` from the workspace for a small interface check.

# Compress a protein flexibility ensemble

A structural analysis pipeline can keep only a small panel of backbone conformations. Several restraint conditions change how frequently each conformation contributes to the ensemble. The archive must store a single panel with one population per retained frame. Downstream users need the mean structure, residue excursions, correlated motion and contact occupancies under every condition.

Complete `Clustering.reduce` in `/workspace/cluster.py` and `Trajectory.profiles` in `/workspace/trajectory.py`. Work below the edit markers in these modules. Preserve the existing alignment, contact construction and representative extraction path. Use only observed frames. Outputs must remain consistent with the archived populations when the condition changes.

Read `/workspace/CONTRACT.md` for the data conventions, interface, validation rules and quantitative limits. Run `python3 smoke.py` from `/workspace` for an interface check. It does not measure accuracy. The hidden verifier runs offline on CPU.

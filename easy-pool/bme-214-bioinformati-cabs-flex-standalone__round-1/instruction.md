# Archive a backbone ensemble for serial fractionation

A structural analysis pipeline must retain a small panel of observed conformations from several replicas. Downstream users run two passes of an ordered affinity separation. Each collection permanently removes material. The remaining mixture determines the next activity required for the specified recovery. The same archive must preserve the initial inventory of every replica, the activity history and the structural profiles of all collections and the final residue.

Complete `Clustering.reduce` in `/workspace/cluster.py` and `Trajectory.profiles` in `/workspace/trajectory.py` below their edit markers. Preserve the existing fitting, contact, representative extraction and fractionation path.

Read `/workspace/CONTRACT.md` for the physical model, interfaces and acceptance criteria. Run `python3 smoke.py` in `/workspace` for a minimal interface check. The hidden verifier runs offline on CPU.

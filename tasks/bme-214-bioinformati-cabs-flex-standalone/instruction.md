# Archive a backbone ensemble for pulse labeling and fractionation

A structural analysis pipeline has room for only one small panel of observed conformations. Several replicas supply material in fixed proportions. A repeated separation labels part of the free material irreversibly, captures a prescribed fraction and lets survivors relax between conformations. Conformations with different contact maps can have very different labeling and exchange rates. The same stored panel must preserve the activity history, tagged yields and structural profiles of both populations through the last wash.

Complete `Clustering.reduce` in `/workspace/cluster.py` and `Trajectory.profiles` in `/workspace/trajectory.py` below their edit markers. Keep the supplied fitting, contact, representative extraction and fractionation path intact.

Read `/workspace/CONTRACT.md` for the physical model, interfaces and acceptance criteria. Run `python3 smoke.py` in `/workspace` for a minimal interface check. The hidden verifier runs offline on CPU.

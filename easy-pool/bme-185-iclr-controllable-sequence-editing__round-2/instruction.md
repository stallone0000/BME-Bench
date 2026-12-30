# Reconstruct paired laboratory trajectories across assay releases

A simulated ward receives paired results from an analyzer whose inlet valve position was not logged. Samples can cross before they reach the chambers. Material left in solution and material bound to the chamber wall both affect later measurements. The two outlets share calibration hardware.

Implement `LabModel.reconstruct` and `LabModel.simulate` in the extension in `/workspace/model.py`. Recover changes to three lab rates and the shared calibration states. Commit each block before the next release. Use the frozen model to replay the original course and a second course with selected changes withheld. Scoring covers temporal changes, directly and indirectly affected labs, the difference between courses and instrument recovery within each regime and overall.

Read `/workspace/CONTRACT.md` for the full specification. You may add local Python modules. Run `python3 smoke.py` in `/workspace` for a small interface check. Leave your implementation there for automatic CPU evaluation. All records and interventions are synthetic and intended only for simulator research.

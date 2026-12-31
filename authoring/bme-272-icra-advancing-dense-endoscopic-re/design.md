# Repair design and reproducibility

The earlier design and receipts are archived under calibration/b-review and runs/final. The earlier phantom is absent from the current verifier. Use the active independent simulator in tests for all comparisons. The fixed seed is development data. A different master seed draws new surfaces, trajectories, noise and artifacts in all 12 acquisition conditions plus three invariant probes. The seed is changed only in an ephemeral container copy of the grader. All candidate files and the image are unchanged between runs. The complete task is frozen before drawing the held-out seed.

The solver uses a coupled inverse-depth field, exposure and pose fit in a rigid seven-frame window. Private regression.py removes chroma entirely to force a nontrivial gain update. Controls include a constant disparity offset model and a stronger planar inverse-depth calibration with the same optimizer as the reference. The second model can absorb a boresight offset and tilt. Field curvature still produces coherent residuals that bias motion and map estimates.

See A-REPORT.md for the final run matrix, measurements and reproduction steps.

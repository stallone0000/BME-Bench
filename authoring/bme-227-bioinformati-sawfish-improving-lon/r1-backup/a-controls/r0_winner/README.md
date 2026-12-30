# Reconstruction record

The source comes from the Harbor trial ending in `8iDMRwp`. The recorded file edits at zero-based rollout lines 41, 48 and 99 were extracted in order, with JavaScript template escaping removed. The private replay script contains those edits only. Run it inside a clean starter workspace. The install script copies the resulting whole graph file without adapting it to Round 1.

The authoring script `check-recovery` starts from the archived Round 0 environment, reruns the edits, checks byte equality against this stored graph and runs the archived verifier. It asserts equality of all 52 metric records against the original trial. The separate `run-r1 r0_winner r0_winner` uses the current Round 1 environment and tests.

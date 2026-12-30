# Recovered Round 0 submission

The archived agent trial stored its command trajectory. In this directory `python3 recover.py` rebuilds `component.py` from the archived starter and the trajectory whose SHA-256 is pinned in the script. Only the inspected Python source-edit blocks are replayed. The branch at step 58 was reverted by the solver with the version-f snapshot at step 65. Experiments on separate files did not enter the submission. The resulting file digest is `00bfdb5cc7afd90af92d3b06e78f14c848b527442dfab0bf17a653705f67a7f9`.

In the parent directory, `./replay` runs the archived Round 0 environment files and verifier against these bytes. The saved result is in `logs/replay.json`. The checker compares the original reward, counts, all regime metrics and pooled values with the archived trial. `./run r0_winner 17031 36` copies the same bytes directly into the Round 1 container. No code adapter or edits to the recovered implementation are needed.

# Winner recovery

The source comes from the actual completed trial of bme-sol-bme-312-ieeetmi-patient--r0-a1-1798717414, trial suffix YXSzFcd. Step 50 printed both modules together. Step 57 added a comment and changed selector formatting. Step 63 changed the residual-band covariance parameters and appearance decay. No edits were made to this solver to accommodate the new receiver.

From the authoring root, recover with `python3 recover_winner.py TRIAL/agent/trajectory.json`. Check `sha256sum -c round0/submission.sha256` and run `./replay_archive.sh` using the Round 1 build. The archive replay first restores the old workspace and then installs the same two Python files used for the new gate. The recorded replay is in round0/replay.log. For the new gate use `./batch.sh r0_winner`.

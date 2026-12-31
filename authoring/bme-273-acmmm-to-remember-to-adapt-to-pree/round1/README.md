# Evidence index

The release gate is ../gate. From the authoring directory use the shared Harbor interpreter to run audit.py and finish.py on the saved results. The latter verifies measured outcomes before writing the report and status. It does not start containers.

* freeze.json lists every release file. seal.py verifies those hashes and the validation copy, whose only differences are the two seeds recorded in seed.
* recorded.json and trajectory.sha256 refer to the original Harbor trial. recover.py verifies the recovered edit bodies against the recorded edits. replay.json reports the archive run. r0_winner.json is the same control measured on the release.
* dev1, dev2, unseen1 and unseen2 identify reference runs. The other four controls are named by directory under ../a-controls. Each result is the verifier JSON augmented by cgroup memory. Each log is the wrapper stderr. The executable batch driver calls ../run once per result.
* physics.py and physics.log check the sensor model on additional diagnostic samples. Run with the shared netbench-audit-scipy interpreter and -B.
* development/ contains superseded trials. The quick diagnostics used approximate spectra and omitted the immutable residual update. Only the complete Docker runs above enter the handoff.

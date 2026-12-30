# Round 2 receipts

The frozen manifest covers the public payload, installer and private tests. Files ending in .log contain complete Docker stdout and stderr. Files ending in .json retain the verifier result after the BEGIN_JSON delimiter. A zero from a control is expected. The archive replay uses the original independent verifier. The other receipts use the Round 2 Role A verifier.

From the authoring directory, run `python3 verify_replay.py` to verify the saved winning submission against its session and `python3 check_grounding.py` to inspect method equivalence. Run `python3 report.py` to validate frozen digests, receipts, discrimination and replication.

For a new Docker replication, build the task's environment directory under the tag in `gate`. Use `./gate r1_winner archived`, `./gate oracle dev1`, `./gate oracle dev2`, `./gate oracle val1`, `./gate oracle val2` and `./gate NAME dev` for each control in the report. Save existing logs before overwriting a run label. Use `./crosscheck` for a separate dense numerical comparison. Delete the tagged image when finished. The script sets the four thread environment variables to two on launch and the test launcher sets the libraries to one thread for verification.

The two pilot logs are exploratory. The first grouped recordings by noise type, the second balanced the same twelve signal and acquisition strata within each of four switching programs. They are excluded from verification receipts.

Use `./exposure` for the separate check of actual switching and outage counts in exposure.json.

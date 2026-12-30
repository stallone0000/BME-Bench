# Unmodified winning modules

The original job retained a trajectory and scores. The detector comes from step 10. The complete engine printed in observation 93 was followed by the recorded edits from steps 95 and 100 (saved under r1) and the edge width change from step 104. Step 107 lists byte counts for both final files. Step 110 only runs checks. The installer copies these two files unmodified to either task version.

The Round 0 replay used the task before edits, checked against the easy-pool copy. Run python3 r1/verify_replay.py from the authoring directory to compare every case in the Docker reproduction with the archived winning job, excluding elapsed time and RSS. The hardened run uses the same installer and sources.

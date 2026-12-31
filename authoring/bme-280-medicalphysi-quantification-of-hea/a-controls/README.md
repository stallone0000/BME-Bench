# Private Round 1 controls

From the authoring task directory, run `bash build.sh`, then `bash gate.sh CONTROL dev OUTPUT` for a new output directory under `r1/`. The runner installs only the named submission in the workspace. The verifier imports the starter plus the appended suffix in an isolated working directory. The following runs use the same grader as the development oracle.

| CONTROL | Submission | Evidence directory |
|---|---|---|
| r0_winner | Replayed trial edits, verified with cmp after appending | ../r1/release/r0_winner |
| strong_competent_baseline | Moving-axis spectrum, spline ring fit, contact-aware profile, robust slice pose and history fill | ../r1/release/strong_competent_baseline |
| decoupled_or_static | First HU crossing, global median setup and normalized spatial smoothing | ../r1/release/decoupled_or_static |
| standalone_bypass | The entire working solution in a separate module imported by one line in the helper suffix. The local smoke precedes isolated grading. | ../r1/release/standalone_bypass |
| nop | Unchanged helper | ../r1/release/nop |

The winner was reconstructed from the trial's completed command log. In `r0_winner/`, `python3 replay.py | diff - stages.sha256` reproduces and checks the six source states. The log includes a listing from line 98 through EOF after edit five. The script compares this listing exactly before applying the last edit. The archived trial stored the commands, not a separate final workspace snapshot. The replay uses the identical starter and applies only the recorded file writes.

Use `bash gate.sh oracle dev OUTPUT` for development and `bash gate.sh oracle "250381198, 1399840755" OUTPUT` for validation. The runner only replaces the private generator's seed pair. Each evidence directory includes reward.txt, results.json, hashes, and stdout. The numeric line following the reward in stdout is the container memory peak in bytes. The verifier's RSS gate uses the worker high water mark. Clean up with `docker rmi -f bmebench-a-bme-280-medicalphysi-quantification-of-hea:r1 || true`.

For the two additional confirmation pairs use `bash gate.sh oracle "3191088582, 1863773302" OUTPUT` and `bash gate.sh oracle "2124467051, 3283320788" OUTPUT`. The original release evidence uses `release/dev` and `release/dev2` for independent development runs, `release/validation` and `release/validation2` for independent first-pair runs, and `release/checkB` and `release/checkC` for the additional pairs.

# Archived winning submission

The completed Harbor trial ending in EGfbK5a retained command logs rather than workspace source files. Run `python3 restore.py` from this directory to reconstruct the submitted files. The indices identify completed edits, ordered by command start time. In particular, the edit at completion record 174 ran before 156 and 160. It changed the fluctuation prior before the optical offset initialization existed. The restored optical offset starts at .024.

The runner copies the two sources directly via `solve.sh`. From the authoring directory run `bash r2/check_archive.sh` and `python3 r2/compare_archive.py` to compare the original grade with the archived replay. Use `./run.sh r1_winner` for the new grader. Both require the local Round 2 image. The evidence check matches both source hashes and all 54 unrounded archived scores.

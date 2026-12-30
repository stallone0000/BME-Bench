
## Reproduction

Run from the private r1 directory. Use the preserved logs for the measurements above. The following commands reproduce the runs, including installation of the three extension sources by solution/solve.sh. The script uses offline disposable containers with two CPU cores and 3 GiB of memory. The task's Harbor allocation remains 4096 MB. Timings include test.sh and compilation. The diagnostic separately exercises smoke after installation. Each numeric replay and fit in test.sh runs in its own unprivileged process in an otherwise empty chroot.

```bash
bash build.sh
bash reconstruct.sh
bash gen.sh regenerated 912806
diff -qr dev regenerated
bash gen.sh recheck "$(cat fresh.seed)"
diff -qr fresh recheck
bash run.sh final oracle1 oracle2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop winner_new_physics
bash run.sh fresh oracle1 oracle2
bash diagnostic.sh
python3 -B check.py
python3 -B summary.py
python3 ../audit_public.py
docker rmi -f bmebench-a-bme-124-iros-cressim-mpm-a-material-point:r1 || true
```

Development fixtures are identical to the shipped tests. The suite named final reads the task fixtures. The suite named fresh substitutes the private holdout JSON files only. The final-results and fresh-results directories contain the per-run JSON and process logs. The other result directories document pilots using earlier thresholds. The frozen results use the same grader and no saved answers. Reports for earlier roles refer to the archived version.

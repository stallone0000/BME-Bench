# Private Round 2 reproduction

The previous handoff, controls and Role A records are under previous. The archived task retains the previous verifier, solution and starter tree. The task's tests are the Role A development verifier. The files in fresh differ only in the scored seed. The same three boundary fixtures apply to both suites. Use the public manifest alone for blind work.

From the benchmark root, the following commands reproduce the full suite and replace the named logs. The scripts use auto-removing, offline two-core containers, with explicit signal cleanup. Each trial starts from the original image.
 
```bash
set -eu
id=bme-230-naturemethod-squidiff-predicting-c
r=authoring/$id/r2
tag=bmebench-a-$id:r2
(cd tasks/$id && sha256sum --check ../../$r/frozen.sha256)
python3 "$r/verify_winner.py"
docker build -t "$tag" tasks/$id/environment
trap 'docker rmi -f "$tag" || true' EXIT
"$r/run.sh" brute
"$r/suite.sh" dev1 dev2 fresh1 fresh2 r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop independent_routing no_continuity
python3 "$r/check.py"
```

The private report generator reads completed logs. The separate solver and grader share the clock and public law. The brute test restricts lineage support so that every compatible path and all assignment pairs can be summed directly. The archived-source comparison checks every session patch and the final files installed by the replay control.

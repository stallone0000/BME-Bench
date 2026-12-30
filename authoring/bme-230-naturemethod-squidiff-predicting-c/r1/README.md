# Private Round 1 reproduction

From the benchmark root, build and reproduce the runs with the task frozen at the hashes in frozen.sha256.

```bash
set -eu
id=bme-230-naturemethod-squidiff-predicting-c
a=authoring/$id/r1
tag=bmebench-a-$id:r1
(cd tasks/$id && sha256sum --check ../../$a/frozen.sha256)
docker build -t "$tag" tasks/$id/environment
trap 'docker rmi -f "$tag" || true' EXIT
python3 "$a/verify_winner.py"
"$a/run.sh" brute
bash "$a/suite.sh" dev1 fresh1 dev2 fresh2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop independent_routing
python3 "$a/check.py"
```

The suite replaces the named log files. Its second seed set is under fresh. The grader, worker, entry point and generators there are identical to the initial Round 1 verifier except for the base seed. Use report.py only when intentionally refreshing the Role A report and status. The earlier authoring files at the task's authoring root refer to Round 0 except for the current handoff, report, status, runner, provenance and controls. Exploratory builds and pilot logs are excluded from the released checks.

## Reproduction

From the private authoring directory on the ARM64 host with the shared base image present, run the following. The config uses named, network-disabled, automatically removed containers with a cleanup trap, 4 GiB, two CPUs, and the four two-thread environment settings. Every build, including the archived replay, uses the same requested Round 1 tag. Docker evidence is under r1/. The run harness stores each complete result JSON and the verifier log including the reward. The validation overlay changes the seed alone.

```bash
set -eu
. ./config
old="$a/../../easy-pool/${id}__round-0"
docker build -t "$tag" "$old/environment"
run_task -v "$old/tests:/tests:ro" "$tag" bash -ec 'bash /controls/r0_winner/run.sh; bash /tests/test.sh >&2; cat /logs/verifier/results.json' > r1/replay.json
build_task
run_task -v "$t/tests:/tests:ro" -v "$(realpath "$a/upstream-repo/R/ascend.R"):/reference.R:ro" "$tag" Rscript --vanilla /controls/audit_r1.R > r1/audit.log
./full.sh dev1 dev2 unseen1 unseen2
./full.sh r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
python3 report.py
docker rmi -f "$tag" || true
```

The handoff scan includes all task text, filenames and symlink checks. PUBLIC-HANDOFF.md contains the public hashes. The full delivery hashes are in r1/frozen.sha256. The public license remains byte-identical to the archive. Harbor 0.28.0 loaded the frozen task (r1/loader.log). Execution used Docker directly with networking disabled. The task metadata retains the default Harbor network mode and offline operation is a contractual requirement. A new independent Role B review and a new solver trial have yet to run.

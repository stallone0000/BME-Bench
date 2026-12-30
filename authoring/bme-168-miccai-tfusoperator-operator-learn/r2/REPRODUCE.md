# Private Round 2 checks

Run from this directory in a copy of the workspace so the original receipts are retained. These scripts assume the same relative directory tree, Linux ARM64 Docker and the local physics image. The requested tag is used for every build. The final suite does not use a network.

## Exact archived replay

The winning edits are already recovered. To regenerate them run `python3 recover.py TRIAL_DIRECTORY`, with the trial directory that contains agent/codex.txt and the raw session. See recovery.log. Before building the new version, use the old starter for the archive comparison.

```bash
task=$(basename "$(realpath ..)")
docker build --network none -t "bmebench-a-$task:r2" "../../../easy-pool/${task}__round-1/environment"
bash trial.sh r1_winner archived
bash archive.sh
```

## Frozen suite

```bash
bash build.sh
bash check.sh
bash run_matrix.sh validation
bash cleanup.sh
```

The matrix uses the recorded seed in validation.seed. The dev seed is in the private verifier. Validation modifies only that seed in the isolated test copy. The execution checks verify the task snapshot, the archive replay, output digests, all 30 margins from both repeats of both roots, control discrimination and wall time against the inner deadline. Control files are checked against control-manifest.txt. A failure of these private authoring checks is separate from the binary benchmark reward.

For review, the JSON files carry unrounded values and the logs end in the reward and cgroup peak memory in bytes. Calibration receipts and earlier freezes are retained for audit. The historical scripts that generated those variants are not required to run the frozen suite.

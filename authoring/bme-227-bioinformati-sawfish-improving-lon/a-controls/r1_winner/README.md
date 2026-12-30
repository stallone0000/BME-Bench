# Recovery of the Round 1 winner

The archived Harbor trial ends in FWRx6BD. The private replay script contains the initial graph heredoc and all five subsequent graph edits in rollout order with the JavaScript template escaping decoded. Run it from a clean Round 1 starter. The install script copies that entire recovered source verbatim. The Round 2 driver and headers retain the original interface and zero-initialize the new tract fields to the no-event hypothesis. No input translation or score adaptation is applied.

These commands reproduce the archived test, then the frozen test. Run them from the task's private authoring directory. Both builds use the same required temporary tag.

```bash
id=$(basename "$PWD")
tag=bmebench-a-$id:r2
docker build -t "$tag" "../../easy-pool/${id}__round-1/environment"
./run-r2 r1_winner recovery
./check-recovery-r2
./run-r2 build
./run-r2 r1_winner r1_winner
docker rmi -f "$tag" || true
```

The check compares all 20 archived metric values with the original trial and verifies source equality after replay.

# Round 0 recovery

The Harbor artifacts retained the session trace and original results. The submitted file was recovered by replaying all seven successful edits against the unchanged starter. The corresponding rollout lines are 39, 48, 97, 118, 137, 163 and 181, counting from one. The replay contains the Python portions with JavaScript string escaping removed. It omits only shell backups, diagnostic and smoke commands. The last command in the session was a read-only check.

Run the following from this directory to verify recovery in a temporary directory.

```sh
(
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp ../../../../easy-pool/bme-271-journalofneu-spec2volcamu-net-a-sp__round-0/environment/model.py "$tmp/"
here=$PWD
(cd "$tmp" && python3 "$here/replay.py")
cmp "$tmp/model.py" model.py
sha256sum model.py
)
```

The installation script copies exactly this model into either container. Compare the original Harbor results in `../../r1/harbor-original.json` with `../../r1-runs/replay_original/results.json` and the new gate in `../../r1-runs/r0_winner/results.json`.

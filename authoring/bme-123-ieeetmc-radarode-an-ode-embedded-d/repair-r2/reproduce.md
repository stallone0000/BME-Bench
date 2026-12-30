# Reproduction from the frozen files

Use this directory as the working directory with the Docker daemon available. The recorded runs are retained. Choose new output names to avoid overwriting logs. Harbor uses the jobs directory and names in native.sh, which should likewise be changed for a repeat if the jobs already exist.

```bash
set -eu
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
img="bmebench-a-$id:dev"
docker build --network=none -t "$img" "$t/environment"
trap 'docker rmi -f "$img" || true' EXIT
./audit.sh
for c in nop standalone_bypass decoupled_or_static strong_competent_baseline r1_winner; do
    ./run.sh "replay-$c" "$c"
done
for panel in dev stress independent blind holdout0 holdout1 holdout2; do
    for i in 1 2; do ./run.sh "replay-$panel-$i" oracle "$panel"; done
done
```

The candidate command installs a solution into a fresh temporary container. Source, solution and tests mounts are read-only. The verifier stages the two editable modules and sends each epoch separately. Results, prediction digest, runtime and RSS are in each results.json. The last line of docker.log is the cgroup peak in bytes. Use the `native-final/` receipts for the final pair of Harbor trials. All older trial and calibration outputs are history. The archived panel summaries do not supply candidate inputs. The sign-off script `report.py` checks the final receipts and manifests before replacing the status.

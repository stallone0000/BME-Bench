#!/bin/bash
set -euo pipefail
r=$(dirname "$(realpath "$0")")
a=$(dirname "$r")
id=$(basename "$a")
root=$(dirname "$(dirname "$a")")
t=$root/tasks/$id
tag=bmebench-a-$id:r2
(cd "$t" && sha256sum -c "$r/freeze.sha256")
(cd "$a" && sha256sum -c "$r/controls.sha256")
cleanup() { docker rmi -f "$tag" || true; }
trap cleanup EXIT
docker build -t "$tag" "$root/easy-pool/${id}__round-1/environment"
bash "$r/run.sh" r1_winner archive
docker build -t "$tag" "$t/environment"
docker run --rm --network none "$tag" bash -ec 'uname -m; pwd; ls -la; sha256sum *' >"$r/image.log"
python3 "$r/audit.py"
bash "$r/check.sh"
bash "$r/negative.sh"
for i in 1 2; do
    bash "$r/run.sh" oracle dev$i
    bash "$r/run.sh" oracle fresh$i "$(cat "$r/fresh.seed")"
done
for k in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do
    bash "$r/run.sh" "$k" "$k"
done
python3 "$r/verify.py"

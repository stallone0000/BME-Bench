#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
cd "$a/../.."
dev=bmebench-a-$id:dev
docker build -q -t "$dev" "tasks/$id/environment"
trap 'docker rmi -f "$dev" || true' EXIT
"$a/validate_assets.sh" >"$a/repair/assets.log"
"$a/probe.sh"
for i in 1 2; do "$a/verify.sh" oracle "dev$i"; done
for i in 1 2; do "$a/verify.sh" oracle "fresh$i" 3857596056; done
for key in strong_competent_baseline global_laplacian standalone_bypass nop decoupled_or_static; do
    "$a/verify.sh" "$key" "$key"
done
for f in proof audit check report; do python3 -B "$a/$f.py"; done

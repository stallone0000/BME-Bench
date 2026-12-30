#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
tag=bmebench-a-$id:r2
docker build -t "$tag" "$t/environment"
trap 'docker rmi -f "$tag" || true' EXIT
"$a/run.sh" archive r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop two_step pooled endpoint_reserve dev1 fresh1 dev2 fresh2 parity fault
python3 "$a/proof.py"
python3 "$a/anonymous.py" | diff - "$a/public.sha256"

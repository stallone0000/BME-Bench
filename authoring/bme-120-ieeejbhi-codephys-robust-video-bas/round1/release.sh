#!/bin/bash
# Run from any directory. Leaves the private receipts under a-controls.
set -euo pipefail
w=$(dirname "$(realpath "$0")")
a=$(dirname "$w")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
image=bmebench-a-$id:r1
cd "$t"
sha256sum -c "$w/release.sha256"
docker build -t "$image" environment
trap 'docker rmi -f "$image" || true' EXIT
bash "$w/audit.sh"
bash "$w/physics.sh"
for suffix in "" "-repeat"; do
    bash "$w/run.sh" oracle "dev$suffix"
    bash "$w/run.sh" oracle "fresh$suffix" "$(cat "$w/validation-seed")"
    bash "$w/run.sh" oracle "unseen$suffix" "$(cat "$w/unseen-seed")"
    bash "$w/run.sh" oracle "postfreeze$suffix" "$(cat "$w/postfreeze-seed")"
    bash "$w/run.sh" oracle "holdout$suffix" "$(cat "$w/holdout-seed")"
    bash "$w/run.sh" oracle "independent$suffix" "$(cat "$w/independent-seed")"
    bash "$w/run.sh" oracle "blind$suffix" "$(cat "$w/blind-seed")"
    bash "$w/run.sh" oracle "qualification$suffix" "$(cat "$w/before/qualification-key")"
done
for method in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop shared_recovery; do
    bash "$w/run.sh" "$method" dev
done
python3 "$w/verify.py"

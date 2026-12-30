#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
task=$(realpath "../../tasks/$(basename "$PWD")")
(cd "$task"; sha256sum --quiet -c "$OLDPWD/results/task.sha256")
case "$1" in
dev|validation)
 for repeat in A B; do ./run.sh oracle "$1-$repeat" "$1"; done;;
archive)
 for ctrl in r1_winner strong_competent_baseline; do ./run.sh "$ctrl" "$ctrl"; done;;
truncated)
 for ctrl in two_stage decoupled_or_static; do ./run.sh "$ctrl" "$ctrl"; done;;
other)
 for ctrl in nop standalone_bypass; do ./run.sh "$ctrl" "$ctrl"; done;;
esac

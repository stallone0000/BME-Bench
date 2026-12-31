#!/usr/bin/env bash
# Rebuild with repair/lock first (retains the recorded holdout seed).
set -euo pipefail
a=$(dirname "$(realpath "$0")")
cd "$a/repair"
mode=${1:?specify dev, unseen, second, original or a control name}
name=${2:-replay-$mode}
case "$mode" in
    dev) ;;
    unseen) export suite="$PWD/held";;
    second) export suite="$PWD/held2";;
    confirm) export suite="$PWD/confirm";;
    original) export suite="$PWD/original";;
    nop|standalone_bypass|decoupled_or_static|strong_competent_baseline)
        export solver="$a/a-controls/$mode";;
    *) exit 2;;
esac
./run "$name"
cat "$name/reward.txt"

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for name in "$@"; do
    action=$name
    seed=dev
    case $name in
        dev*) action=oracle ;;
        fresh*) action=oracle; seed=$(cat runs/repair/fresh.seed) ;;
        pilot*) action=oracle; seed=${name#pilot} ;;
    esac
    bash run.sh "$action" "$seed" > "runs/repair/$name.json" 2>"runs/repair/$name.log"
    cat "runs/repair/$name.log"
done

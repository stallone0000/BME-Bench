#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p runs/final
for name in "$@"; do
    action=$name
    seed=dev
    case $name in
        dev*) action=oracle ;;
        fresh*) action=oracle; seed=$(cat fresh.seed) ;;
    esac
    bash run.sh "$action" "$seed" > "runs/final/$name.log" 2>&1
    tail -1 "runs/final/$name.log"
done

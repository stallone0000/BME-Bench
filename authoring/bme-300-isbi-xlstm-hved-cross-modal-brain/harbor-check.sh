#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(realpath ../..)
id=$(basename "$PWD")
jobs="$root/synth/a-repair-jobs"
seed=$(cat repair/holdout.seed)
for agent in oracle nop; do
    job="sql-300-$agent-$seed"
    env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
       /data/shared/envs/harbor-bench/bin/harbor run -e docker -p "$root/tasks/$id" \
       -a "$agent" --jobs-dir "$jobs" --job-name "$job" >"repair/harbor-$agent.log" 2>&1
    cat "$jobs/$job/result.json"
    cp "$jobs/$job"/*/verifier/results.json "repair/harbor-$agent.json"
done

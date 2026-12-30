#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(echo "$PWD")")
cd ../..
source /data/shared/envs/harbor-bench/bin/activate
for agent in oracle; do
 env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$PWD/synth/a-repair-jobs" --job-name "$id-$agent-$1"
done

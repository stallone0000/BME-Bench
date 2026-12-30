#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
id=bme-117-npjdigitalme-braincsd-a-hierarchic
b=$(realpath "$(dirname "$0")")
cd "$b/../../../.."
jobs=$PWD/synth/b-verify-jobs
for agent in "$@"; do
if test -d "$jobs/$id-$agent"; then mv "$jobs/$id-$agent" "$(mktemp -d "$b/old-$agent.XXXXXX")/job"; fi
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$jobs" --job-name "$id-$agent" >"$b/harbor-$agent.log" 2>&1
tail -20 "$b/harbor-$agent.log"
done

#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
id=bme-115-ieeejbhi-dbconformer-dual-branch-c
jobs=$PWD/synth/b-verify-jobs
for agent in oracle nop; do
if [ -e "$jobs/$id-$agent" ]; then mv "$jobs/$id-$agent" "$jobs/$id-$agent-$(date +%s)"; fi
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$jobs" --job-name "$id-$agent"
done

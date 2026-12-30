#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
id=bme-129-recomb-hierarchical-spatio-tempora
jobs=$PWD/synth/b-verify-jobs
for agent in "$@"; do
 if test -e "$jobs/$id-$agent"; then mv "$jobs/$id-$agent" "$jobs/$id-$agent.previous.$(date +%s)"; fi
 env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$jobs" --job-name "$id-$agent"
done

#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
id=bme-128-iccv-egoppg-heart-rate-estimation
source /data/shared/envs/harbor-bench/bin/activate
jobs=$PWD/synth/b-verify-jobs
rm -rf "$jobs/$id-oracle" "$jobs/$id-nop"
for agent in oracle nop; do
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$jobs" --job-name "$id-$agent"
done

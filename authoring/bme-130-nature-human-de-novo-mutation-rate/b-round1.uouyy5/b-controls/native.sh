#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
cd "$(dirname "$0")"/../../..
id=bme-130-nature-human-de-novo-mutation-rate
jobs=$PWD/synth/b-verify-jobs
rm -rf "$jobs/$id-oracle" "$jobs/$id-nop"
for mode in oracle nop; do
    env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    harbor run -e docker -p "$PWD/tasks/$id" -a "$mode" --jobs-dir "$jobs" --job-name "$id-$mode" > "authoring/$id/b-controls/harbor-$mode.log" 2>&1
done

#!/bin/bash
set -eu
source /data/shared/envs/harbor-bench/bin/activate
id=bme-104-ieeetmi-landmark-free-preoperative
jobs="$PWD/synth/b-verify-jobs"
for mode in oracle nop; do
 rm -rf "$jobs/$id-$mode"
 env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$mode" --jobs-dir "$jobs" --job-name "$id-$mode"
done

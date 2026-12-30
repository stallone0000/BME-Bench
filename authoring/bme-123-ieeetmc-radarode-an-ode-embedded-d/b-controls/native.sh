#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
j=$PWD/synth/b-verify-jobs
for mode in "$@"; do
rm -rf "$j/$id-$mode"
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$mode" --jobs-dir "$j" --job-name "$id-$mode"
done

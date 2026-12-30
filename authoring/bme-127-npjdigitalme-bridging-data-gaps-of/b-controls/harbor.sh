#!/bin/bash
source /data/shared/envs/harbor-bench/bin/activate
id=bme-127-npjdigitalme-bridging-data-gaps-of
root=/data/shared/benchmarks/bme-bench
jobs=$root/synth/b-verify-jobs
for ag in oracle nop; do
rm -rf "$jobs/$id-$ag"
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$root/tasks/$id" -a "$ag" --jobs-dir "$jobs" --job-name "$id-$ag"
done

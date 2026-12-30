#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
id=bme-132-medicalphysi-compressed-radiothera
root=/data/shared/benchmarks/bme-bench
jobs=$root/synth/b-verify-jobs
harbor --version
rm -rf "$jobs/$id-oracle" "$jobs/$id-nop"
for agent in oracle nop; do
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$root/tasks/$id" -a "$agent" --jobs-dir "$jobs" --job-name "$id-$agent"
done

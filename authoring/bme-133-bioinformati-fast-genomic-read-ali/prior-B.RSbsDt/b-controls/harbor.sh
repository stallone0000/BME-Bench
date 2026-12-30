#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
cd /data/shared/benchmarks/bme-bench
id=bme-133-bioinformati-fast-genomic-read-ali
jobs=$PWD/synth/b-verify-jobs
rm -rf "$jobs/$id-oracle" "$jobs/$id-nop"
for agent in oracle nop; do
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$jobs" --job-name "$id-$agent"
done

#!/bin/bash
source /data/shared/envs/harbor-bench/bin/activate
cd /data/shared/benchmarks/bme-bench
task=bme-111-ieeetmi-cross-distribution-diffusi
jobs="$PWD/synth/b-verify-jobs"
for agent in oracle nop; do
  rm -rf "$jobs/$task-$agent"
  env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$task" -a "$agent" --jobs-dir "$jobs" --job-name "$task-$agent"
done

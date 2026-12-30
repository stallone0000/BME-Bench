#!/bin/bash
source /data/shared/envs/harbor-bench/bin/activate
idtask=bme-134-ieeetmi-from-slice-to-sequence-aut
base=/data/shared/benchmarks/bme-bench
jobs=$base/synth/b-verify-jobs
for agent in oracle nop; do
rm -rf "$jobs/$idtask-$agent"
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$base/tasks/$idtask" -a "$agent" --jobs-dir "$jobs" --job-name "$idtask-$agent"
done

#!/bin/bash
set -eu
source /data/shared/envs/harbor-bench/bin/activate
id=bme-131-physicsinmed-dp-mdm-detail-preserv
j=$PWD/synth/b-verify-jobs
rm -rf "$j/$id-oracle" "$j/$id-nop"
for agent in oracle nop; do
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$j" --job-name "$id-$agent"
done

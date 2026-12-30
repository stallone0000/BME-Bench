#!/bin/bash
source /data/shared/envs/harbor-bench/bin/activate
id=bme-132-medicalphysi-compressed-radiothera
j=$PWD/synth/b-verify-jobs
for agent in oracle nop; do
rm -rf "$j/$id-$agent"
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$j" --job-name "$id-$agent"
done

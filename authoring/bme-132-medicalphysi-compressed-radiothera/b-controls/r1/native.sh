#!/bin/bash
set -e
id=bme-132-medicalphysi-compressed-radiothera
source /data/shared/envs/harbor-bench/bin/activate
jobs=$PWD/synth/b-verify-jobs
for role in oracle nop; do
 rm -rf "$jobs/$id-$role"
 env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$role" --jobs-dir "$jobs" --job-name "$id-$role"
done

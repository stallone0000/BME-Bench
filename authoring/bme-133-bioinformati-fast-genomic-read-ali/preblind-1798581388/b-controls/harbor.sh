#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
id=bme-133-bioinformati-fast-genomic-read-ali
for mode in oracle nop; do
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$mode" --jobs-dir "$PWD/synth/b-verify-jobs" --job-name "$id-$mode"
done

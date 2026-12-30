#!/bin/bash
set -eu
a=$(dirname "$(dirname "$(realpath "$0")")")
id=${a##*/}
cd "$a/../.."
source /data/shared/envs/harbor-bench/bin/activate
jobs="$PWD/synth/a-repair-jobs"
for mode in oracle nop; do
    name="$id-$mode-$(date +%s)"
    echo "$jobs/$name" > "$a/repair/$mode.job"
    env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY LITELLM_LOCAL_MODEL_COST_MAP=True harbor run -e docker -p "$PWD/tasks/$id" -a "$mode" --jobs-dir "$jobs" --job-name "$name"
done

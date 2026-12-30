#!/bin/bash
set -e
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
cd "$a/../.."
source /data/shared/envs/harbor-bench/bin/activate
jobs="$PWD/synth/a-repair-jobs"
name="$id-$(date +%s)"
echo "$jobs/$name" > "$a/repair-job.txt"
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a oracle --jobs-dir "$jobs" --job-name "$name"

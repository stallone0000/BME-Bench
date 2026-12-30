#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
id=bme-104-ieeetmi-landmark-free-preoperative
jobs="$PWD/synth/b-verify-jobs"
harbor --version
for agent in "$@"; do
  rm -rf "$jobs/$id-$agent"
  env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$jobs" --job-name "$id-$agent"
done

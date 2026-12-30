#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
jobs=$(mktemp -d "$a/harbor.XXXXXX")
echo "$jobs"
for agent in oracle nop; do
  env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$jobs" --job-name "$id-$agent"
done

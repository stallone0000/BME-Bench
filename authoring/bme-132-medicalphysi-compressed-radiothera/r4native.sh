#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source /data/shared/envs/harbor-bench/bin/activate
id=${PWD##*/}
jobs=$(mktemp -d "$PWD/r4/final/jobs-XXXXXX")
harbor --version
for agent in oracle nop; do
  env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$(realpath ../../tasks/$id)" -a "$agent" --jobs-dir "$jobs" --job-name "$agent"
done
echo "$jobs" > r4/final/native_path

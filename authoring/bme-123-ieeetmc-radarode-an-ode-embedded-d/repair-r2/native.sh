#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
a=$(dirname "$here")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
source /data/shared/envs/harbor-bench/bin/activate
export LITELLM_LOCAL_MODEL_COST_MAP=True
for mode in "$@"; do
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$t" -a "$mode" --jobs-dir "$here/native-final" --job-name "r2-$mode" > "$here/native-final-$mode.log" 2>&1
tail -22 "$here/native-final-$mode.log"
done

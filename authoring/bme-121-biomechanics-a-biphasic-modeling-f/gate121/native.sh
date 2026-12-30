#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
a=$(realpath "$(dirname "$0")/..")
id=$(basename "$a")
cd "$a/../.."
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$1" --jobs-dir "$a/gate121/native" --job-name "$id-$1"

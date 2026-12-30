#!/bin/bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$(dirname "$here")")
cd "$here/../../.."
source /data/shared/envs/harbor-bench/bin/activate
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a oracle --jobs-dir "$here/jobs" --job-name "native-$(date +%s)"

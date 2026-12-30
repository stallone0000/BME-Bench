#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
cd "$a/../.."
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a oracle --jobs-dir "$a/recheck/jobs" --job-name "oracle-$(date +%s)"

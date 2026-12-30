#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
source /data/shared/envs/harbor-bench/bin/activate
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$(realpath "../../tasks/$id")" -a oracle --jobs-dir "$PWD/repair/jobs" --job-name "oracle-$(date +%s)"

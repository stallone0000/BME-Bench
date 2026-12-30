#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
cd "$(dirname "$0")"
id=$(basename "$PWD")
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$(realpath ../../tasks/$id)" -a oracle --jobs-dir "$PWD/results/r3/harbor" --job-name "$1"

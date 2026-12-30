#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
source /data/shared/envs/harbor-bench/bin/activate
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$t" -a oracle --jobs-dir "$PWD/native" --job-name "oracle-$(date +%s)"

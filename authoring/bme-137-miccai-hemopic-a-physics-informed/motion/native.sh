#!/bin/bash
set -eu
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
root=$(dirname "$(dirname "$a")")
source /data/shared/envs/harbor-bench/bin/activate
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$root/tasks/$id" -a oracle --jobs-dir "$a/motion/jobs" --job-name "replay-$(date +%s)"

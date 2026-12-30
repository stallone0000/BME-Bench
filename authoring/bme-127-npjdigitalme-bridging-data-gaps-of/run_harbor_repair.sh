#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
root=$(realpath "$a/../..")
source /data/shared/envs/harbor-bench/bin/activate
cd "$root"
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$root/tasks/$id" -a oracle --jobs-dir "$root/synth/a-verify-jobs" --job-name "$id-repair-$(date +%s)"

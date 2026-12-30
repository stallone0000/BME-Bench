#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
id=bme-111-ieeetmi-cross-distribution-diffusi
jobs="$PWD/synth/a-repair-jobs"
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a oracle --jobs-dir "$jobs" --job-name "$id-$(date +%s)"

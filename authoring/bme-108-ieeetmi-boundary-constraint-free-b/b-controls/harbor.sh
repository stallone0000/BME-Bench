#!/bin/bash
set -e
source /data/shared/envs/harbor-bench/bin/activate
id=bme-108-ieeetmi-boundary-constraint-free-b
jobs=$PWD/synth/b-verify-jobs
agent=${1:?}
case $agent in oracle|nop) ;; *) exit 1;; esac
rm -rf "$jobs/$id-$agent"
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$jobs" --job-name "$id-$agent"

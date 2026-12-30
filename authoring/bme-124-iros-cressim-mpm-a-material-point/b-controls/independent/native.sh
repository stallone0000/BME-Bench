#!/bin/bash
source /data/shared/envs/harbor-bench/bin/activate
i=bme-124-iros-cressim-mpm-a-material-point
jobs=$PWD/synth/b-verify-jobs
rm -rf "$jobs/$i-$1"
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$i" -a "$1" --jobs-dir "$jobs" --job-name "$i-$1"

#!/bin/bash
set -eu
source /data/shared/envs/harbor-bench/bin/activate
id=bme-111-ieeetmi-cross-distribution-diffusi
j=$PWD/synth/b-verify-jobs
for agent in oracle nop; do
 if test -d "$j/$id-$agent"; then
   mv "$j/$id-$agent" "$(mktemp -d "$PWD/authoring/$id/b-controls/native.XXXXXX")/"
 fi
 env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$j" --job-name "$id-$agent"
done

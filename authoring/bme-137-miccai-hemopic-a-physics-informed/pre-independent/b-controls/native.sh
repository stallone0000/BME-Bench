set -e
source /data/shared/envs/harbor-bench/bin/activate
id=bme-137-miccai-hemopic-a-physics-informed
jobs=$PWD/synth/b-verify-jobs
for x in oracle nop; do
 rm -rf "$jobs/$id-$x"
 env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$x" --jobs-dir "$jobs" --job-name "$id-$x"
done

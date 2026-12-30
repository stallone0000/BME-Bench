#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
id=${PWD##*/}
tag=bmebench-a-$id:r1
task=$(realpath "../../tasks/$id")
if [[ $1 == build ]]; then
 docker build --network none --pull=false -t "$tag" "$task/environment" 2>&1 | tee r1/logs/build.log
 exit
fi
name=$1
files=$PWD/a-controls/${name%%-*}
[[ $name != oracle* ]] || files=$task/solution
[[ $name != archive* ]] || { task=$(realpath "../../easy-pool/${id}__round-0"); files=$PWD/a-controls/r0_winner; }
mkdir -p "r1/logs/$name"
docker run --rm --network none --cpus 2 --memory 4g --memory-swap 4g -e "NEWSEED=${2:-}" \
 -v "$task/tests:/frozen:ro" -v "$files:/solution:ro" -v "$PWD/r1/logs/$name:/out" "$tag" bash -ec '
 cp -r /frozen /tests
 if [[ $NEWSEED ]]; then sed -i "s/^SEED = .*/SEED = $NEWSEED/" /tests/bench.py; fi
 /solution/solve.sh
 start=$(date +%s.%N)
 /tests/test.sh
 end=$(date +%s.%N)
 cp /logs/verifier/{results.json,reward.txt} /out/
 echo "$start $end $(cat /sys/fs/cgroup/memory.peak)" >/out/time
 cat /out/{results.json,reward.txt,time}' 2>&1 | tee "r1/logs/$name.log"

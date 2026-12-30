#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tag=bmebench-a-bme-133-bioinformati-fast-genomic-read-ali:dev
T=$(realpath "../../tasks/${PWD##*/}")
mkdir -p evidence
for name in "$@"; do
    seed=3197107
    exe=/solution/solve.sh
    cutoff=''
    case $name in
        build) docker build --network none -t "$tag" "$T/environment" >evidence/build.log 2>&1; continue ;;
        reserve*) seed=61948101 ;;
        blind*) seed=8047619 ;;
        fresh*) seed=47092153 ;;
        unseen*) seed=12768431 ;;
        stress*) seed=908537 ;;
        dev*) ;;
        cutoff*) exe=/controls/strong_competent_baseline/apply.sh; cutoff=.${name#cutoff} ;;
        *) exe=/controls/$name/apply.sh ;;
    esac
    mkdir -p "evidence/$name"
    docker run --rm --cpus=2 --memory=3g --memory-swap=3g --network none \
      -v "$T/tests:/template:ro" -v "$T/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" \
      -v "$PWD/evidence/$name:/logs/verifier" "$tag" bash -euc '
        cp -r /template /tests
        sed -i "s/3197107+7919/$1+7919/" /tests/generate.py
        grep random.Random /tests/generate.py
        "$2" "$3"
        time bash /tests/test.sh
        echo reward "$(cat /logs/verifier/reward.txt)"
        echo peak "$(cat /sys/fs/cgroup/memory.peak)"
      ' _ "$seed" "$exe" "$cutoff" > "evidence/$name/log" 2>&1
    tail -14 "evidence/$name/log"
done

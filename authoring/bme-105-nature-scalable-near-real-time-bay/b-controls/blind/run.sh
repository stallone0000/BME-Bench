#!/bin/bash
set -eu
base=$(dirname "$(realpath "$0")")
a=$(realpath "$base/../..")
t=$(realpath "$a/../../tasks/$(basename "$a")")
for tag in "$@"; do
 d="$base/$tag"
 mkdir -p "$d/logs"
 cp -r "$t/environment/." "$d/src/"
 case $tag in
   medoids|strong|deep1024|archived|static)
     cp "$a/b-controls/deep/src/core/"{ancestral_tree_prober,coalescent}.cpp "$d/src/core/"
     case $tag in
       medoids) sed "/std::mt19937/,$ d" "$a/a-controls/strong_competent_baseline/core/panel.cpp" > "$d/src/core/panel.cpp"; cat "$base/medoids.inc" >> "$d/src/core/panel.cpp";;
       strong) cp "$a/a-controls/strong_competent_baseline/core/panel.cpp" "$d/src/core/";;
       deep1024) cp "$a/b-controls/deep/src/core/panel.cpp" "$d/src/core/";;
       archived) cp "$a/b-controls/archived/src/core/panel.cpp" "$d/src/core/";;
       static) cp "$base/static.cpp" "$d/src/core/panel.cpp";;
     esac;;
   bypass) cp "$base/standalone.cpp" "$d/src/"; g++ -std=c++20 "$d/src/standalone.cpp" -o "$d/src/panel"; "$d/src/panel" < "$d/src/tiny.in" > "$d/src/output";;
 esac
 docker run --rm --network none --cpus=2 --memory=3g --memory-swap=3g -v "$d/src:/workspace:ro" -v "$t/tests:/tests:ro" -v "$d/logs:/logs/verifier" bmebench-base-compbio-gpu:arm64 bash -ec '/tests/test.sh; cat /sys/fs/cgroup/memory.peak > /logs/verifier/peak' > "$d/run.log"
 cat "$d/logs/reward.txt"
done

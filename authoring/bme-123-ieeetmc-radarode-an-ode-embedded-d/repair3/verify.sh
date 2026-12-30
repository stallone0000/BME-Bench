#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(realpath ..)
id=$(basename "$a")
t=$(realpath "../../../tasks/$id")
docker build -t bmebench-a-$id:dev "$t/environment" >build.log 2>&1
for i in dev fresh holdout; do
 suite=$t/tests
 if [ "$i" != dev ]; then
    suite=$PWD/$i
    seed=76132941
    if [ "$i" = holdout ]; then seed=319765807; fi
    mkdir -p "$suite"
    cp -r "$t/tests/." "$suite/"
    sed -i "s/905017/$seed/" "$suite/phantom.py"
 fi
 (for j in 1 2; do bash run.sh "$i$j" "$t/solution" "$suite"; done) &
done
(for i in nop standalone_bypass decoupled_or_static strong_competent_baseline; do bash run.sh "$i" "$a/a-controls/$i"; done) &
wait

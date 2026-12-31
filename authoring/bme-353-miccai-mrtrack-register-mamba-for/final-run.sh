#!/bin/bash
set -eu
for group in 'dev1 dev2 fresh1 fresh2 regression' 'blind1 blind2 nop standalone_bypass decoupled_or_static strong_competent_baseline'; do
(for name in $group; do ./run.sh "${name%[12]}" > "logs/$name" 2>&1; echo "$name"; tail -3 "logs/$name"; done) &
done
wait

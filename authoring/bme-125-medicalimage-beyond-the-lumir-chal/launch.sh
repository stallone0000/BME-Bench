#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
python3 limits.py
python3 handoff.py
(cd ../..; sha256sum tasks/$id/{tests,solution,environment}/* tasks/$id/{task.toml,instruction.md}) >evidence/r2/current.sha256
mkdir -p evidence/r2/release
docker build -q -t bmebench-a-$id:dev "$t/environment"
for runs in 'dev1 dev2' 'fresh1 fresh2' 'nop standalone_bypass' 'strong_competent_baseline decoupled_or_static'; do bash gate.sh $runs >evidence/r2/release/${runs%% *}.out 2>&1 & done
wait

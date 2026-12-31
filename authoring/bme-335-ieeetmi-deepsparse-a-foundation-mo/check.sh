#!/bin/bash
set -eu
cd "$(dirname "$0")"
kind=$1
where=/private/a-controls/$kind
[[ $kind = oracle ]] && where=/solution
testdir=/tests
prepare=''
if [[ $2 = stress ]]; then
  prepare='cp -r /tests /tmp/stress; sed -i "s/^SEED = .*/SEED = 74093138/" /tmp/stress/verify.py;'
  testdir=/tmp/stress
fi
./docker.sh "bash $where/solve.sh; $prepare time bash $testdir/test.sh; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak"

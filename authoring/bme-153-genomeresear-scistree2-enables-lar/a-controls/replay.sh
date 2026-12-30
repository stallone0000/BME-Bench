#!/bin/bash
set -eu
id=bme-153-genomeresear-scistree2-enables-lar
root=$(cd "$(dirname "$0")"/../../.. && pwd)
cd "$root"
c=$root/authoring/$id/a-controls
t=$root/tasks/$id
testdir=$t/tests
solution=$t/solution
control=$1
logdir=$c/logs/round1/$control
install="bash /control/install.sh"
case "$control" in
  oracle*) control=oracle; install='bash /solution/solve.sh';;
  original) control=r0_winner; testdir=$root/easy-pool/${id}__round-0/tests;;
esac
if [[ $1 == oracle_fresh* ]]; then testdir=$c/validation; fi
mkdir -p "$logdir"
docker run --rm --cpus=2 --memory=4g --network=none \
  -v "$testdir:/tests:ro" -v "$solution:/solution:ro" -v "$c/$control:/control:ro" \
  -e PYTHONDONTWRITEBYTECODE=1 -v "$logdir:/logs/verifier" \
  "bmebench-a-$id:r1" bash -ec "$install && bash /tests/test.sh" > "$logdir/run.log" 2>&1
tail -8 "$logdir/run.log"

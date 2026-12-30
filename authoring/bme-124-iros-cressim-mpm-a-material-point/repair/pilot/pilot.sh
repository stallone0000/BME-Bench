#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$a/../../tasks/$id
docker run --rm --network none --memory=2800m --cpus=2 -v "$PWD:/study" -v "$t/solution:/solution:ro" "bmebench-a-$id:dev" bash -ec '
/solution/solve.sh
./build.sh
ln -s bench solver
ln -s /study/pilot-data /tests
mkdir /task
ln -s /tests /task/tests
python3 /study/pilot.py >/study/generation.log
cd /tests
python3 -c "from grade import *
rows=[]
for i in range(12):
    r=evaluate(Path(\"/workspace\"),i)
    report(i,r,worst_limit)
    rows.append(r)
report(\"mean\",np.mean(rows,0),mean_limit)
report(\"max\",np.max(rows,0),worst_limit)"'

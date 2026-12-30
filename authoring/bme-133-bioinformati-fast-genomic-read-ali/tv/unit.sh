#!/bin/bash
set -eu
d=$(dirname "$(realpath "$0")")
id=$(basename "$(dirname "$d")")
t=$(dirname "$(dirname "$(dirname "$d")")")/tasks/$id
docker run --rm --network none --memory=3g --cpus=2 -v "$t/tests:/tests:ro" -v "$d/projection.cpp:/projection.cpp:ro" bmebench-a-$id:dev bash -ec '
make && ./smoke.sh
g++ -O2 -I. -I/tests /projection.cpp -o check
./check | tee values
python3 -c "a,b=[list(map(float,l.split())) for l in open(\"values\")]; assert len(a)==len(b)==6 and max(abs(x-y) for x,y in zip(a,b))<1e-12"
'

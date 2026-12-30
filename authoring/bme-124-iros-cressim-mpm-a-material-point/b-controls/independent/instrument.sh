#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD:/private:ro" -v "$PWD/../../../../tasks/$id:/task:ro" "bmebench-b-$id:verify" bash -ec '
cp -r /task/tests /tests
/task/solution/solve.sh
sed -i "1i#include <cstdio>\nstatic struct Stats {double m=0; ~Stats(){fprintf(stderr,\"peak %.16g\\\\n\",sqrt(m));}} peak;" /tests/observer.cpp
sed -i "1i#include <cmath>" /tests/observer.cpp
sed -i "/if(!(err.dot/i\   peak.m=std::max(peak.m,err.dot(err));" /tests/observer.cpp
sed -i "/out.seek(0)/i\        err.seek(0); print(err.read(200))" /tests/grade.py
/tests/test.sh
cat /sys/fs/cgroup/memory.peak
cat /logs/verifier/reward.txt
' > instrument.log 2>&1

#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
t=$PWD/../../../../tasks/$id
docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/checks:ro" -v "$t/solution:/solution:ro" "bmebench-b-$id:verify" bash -ec '
cp -r /checks /tests
sh /solution/solve.sh
sed -i "1i #include <cstdio>\nstatic double peak=0; struct ReportPeak { ~ReportPeak(){fprintf(stderr,\"%.17g\\\\n\",__builtin_sqrt(peak));} } meter;" /tests/observer.cpp
sed -i "/if(!(e<=/i\  peak=std::max(peak,e);" /tests/observer.cpp
sed -i "/if run:$/a\            err.seek(0); print(err.read().decode(),file=sys.stderr)" /tests/grade.py
time /tests/test.sh >&2
cat /logs/verifier/reward.txt >&2
cat /sys/fs/cgroup/memory.peak >&2
cat /logs/verifier/results.json' > measure.json 2>measure.log

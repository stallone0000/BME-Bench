#!/bin/bash
# usage: run.sh <control_dir> <out_dir> [seeds]
set -u
IMG=bmebench-b-bme-130-nature-human-de-novo-mutation-rate:verify
TESTS=/data/shared/benchmarks/bme-bench/tasks/bme-130-nature-human-de-novo-mutation-rate/tests
CTRL=$(readlink -f "$1"); OUT=$(readlink -f -m "$2"); SEEDS=${3:-}
mkdir -p "$OUT"
docker run --rm --network none --cpus 2 --memory 4096m -v "$TESTS":/tests_src:ro -v "$CTRL":/ctrl:ro -v "$OUT":/out \
  -e SEEDS="$SEEDS" $IMG bash -c 'cp /ctrl/*.py /workspace/ && cp -r /tests_src /tests && \
  if [ -n "$SEEDS" ]; then export BMEV_SEEDS=$SEEDS; fi; bash /tests/test.sh > /out/test.out 2> /out/time.err; cp /logs/verifier/* /out/; chmod -R a+rwX /out'
python3 - "$OUT/results.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
print("reward",r.get("reward"),r["counts"])
for c in r["cases"]:
    if not c["pass"]: print("FAIL",c["name"],c.get("detail","")[:220])
for s,v in (r.get("scores") or {}).items(): print("%-11s"%s, " ".join("%.5f"%x for x in v.values()))
print("workers", r.get("workers")); print("elapsed", r.get("elapsed_sec"))
PY

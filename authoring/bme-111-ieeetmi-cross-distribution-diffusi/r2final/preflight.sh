#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" -e PYTHONPATH=/workspace bmebench-a-$id:dev python3 -c '
from pathlib import Path
src=Path("/tests/scans.py").read_text()
for seed in range(860773536,860773636):
    ns={}
    exec(src.replace("603710+",f"{seed}+"),ns)
    try:
        for g in range(4):
            for k in range(3):
                assert len(list(ns["examination"](g,k)))==2
    except AssertionError:
        print(seed,g,k,"rejected",flush=True)
        continue
    print(seed,"valid")
    break' >preflight.log
cat preflight.log
awk '$2=="valid" {print $1}' preflight.log >blind-seed

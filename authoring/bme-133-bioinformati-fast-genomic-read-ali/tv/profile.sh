#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 -B burden.py > dev-burden.txt
python3 -B burden.py "$(cat release/unseen)" > fresh-burden.txt
python3 - <<'PY'
for tag in ['dev','fresh']:
    rows=[list(map(int,line.split())) for line in open(tag+'-burden.txt')]
    assert len(rows)==12
    for k,repeat,both,single in rows:
        assert .2<=repeat/40<=.7
        assert .58<=both/960<=.68
        assert .44<=single/960<=.61
    print(tag,[(min(c),max(c)) for c in list(zip(*rows))[1:]])
PY

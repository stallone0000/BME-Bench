#!/bin/bash
set -eu
id=bme-131-physicsinmed-dp-mdm-detail-preserv
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/source:ro" -v "$PWD/tasks/$id/solution:/solution:ro" bmebench-b-$id:verify bash -ec '
sh /solution/solve.sh
cp -r /source /tests
chmod 700 /tests
for Hz in 146 78; do
sed "s/146 if d==3/$Hz if d==3/" /source/trains.py >/tests/trains.py
cd /tests
python3 -B - "$Hz" <<"PY"
from grade import *
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    stage(folder)
    for i in (3,9):
        d,t=scan(i)
        raw,z,p=execute(folder,d,time.monotonic()+100,dict(working_bytes=0))
        print(sys.argv[1],i,*metrics(d,t,z,p))
PY
done'

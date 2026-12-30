#!/bin/bash
set -eu
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
docker run --rm --network none --memory 4096m --cpus 2 -v "$PWD/tasks/$id/tests:/tests:ro" bmebench-b-$id:verify bash -ec '
cp nets/decoder.py /tmp/base
echo "# delta" >>nets/readout.py
/tests/test.sh
python3 -c "import json; r=json.load(open(\"/logs/verifier/results.json\")); assert r[\"counts\"][\"pass\"]==0; print(r[\"cases\"][0])"
cp /tests/nets/readout.py nets/
sed -i "/raise NotImplemented/c\\        return radar" nets/decoder.py
sed -i "/raise NotImplemented/c\\        import numpy as np; return np.full((12,3),np.nan)" nets/ODE_solver.py
/tests/test.sh
python3 -c "import json; r=json.load(open(\"/logs/verifier/results.json\")); assert r[\"counts\"][\"pass\"]==1; print(r[\"cases\"][1])"
'

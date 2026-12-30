#!/bin/bash
set -eu
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
v=$PWD/tasks/$id/tests
p=$PWD/authoring/$id/b-controls/logscale
mkdir -p "$p"
sed 's/sigma = u(.38, 2.59, (50, 1))/sigma = np.exp(u(np.log(.38), np.log(2.59), (50, 1)))/' "$v/phantom.py" >"$p/phantom.py"
docker run --rm --cpus 2 --memory 4096m --network none -v "$v:/tests:ro" -v "$p/phantom.py:/tests/phantom.py:ro" -v "$PWD/tasks/$id/solution:/solution:ro" -v "$p:/logs/verifier" bmebench-b-$id:verify bash -c 'bash /solution/solve.sh && /tests/test.sh'

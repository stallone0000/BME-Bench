#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
c=$PWD/authoring/$id/b-controls
t=$PWD/tasks/$id
docker run --network none --memory 4g --cpus 2 --rm -v "$t:/input:ro" -v "$c:/controls:ro" -e MODE="$1" bmebench-base-imaging-gpu:arm64 bash -ec '
mkdir -p /workspace; cp -r /input/environment/. /workspace/
cp -r /input/tests /tests
cd /workspace
case $MODE in
oracle) bash /input/solution/solve.sh ;;
standalone-bypass) cp /controls/bypass.py engine.py ;;
nop) : ;;
archived) cp /controls/classical.py models/; sed -i "/raise NotImplementedError/c\\        from .classical import pose\\n        return pose(frame)" models/matching.py; sed -i "/raise NotImplementedError/c\\        from .classical import refine\\n        return refine(frame,initial)" models/deform.py ;;
*) cp models/deform.py models/base.py; cp /controls/matching.py models/
   cp /controls/$MODE.py models/deform.py ;;
esac
bash /tests/test.sh
cat /logs/verifier/reward.txt; if [ "$MODE" != oracle ]; then grep -qx 0.0 /logs/verifier/reward.txt; fi
cat /logs/verifier/results.json' > "$c/$1.log"
sed '1,/^{$/{ /^{$/!d; }' "$c/$1.log" > "$c/$1.json"
python3 "$c/summary.py" "$c/$1.json"

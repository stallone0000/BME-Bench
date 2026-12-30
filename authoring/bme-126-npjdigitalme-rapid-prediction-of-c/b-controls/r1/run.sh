#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-126-npjdigitalme-rapid-prediction-of-c
t=$(realpath "../../../../tasks/$id")
for label;do
mkdir -p "$label"
docker run --rm --network none --cpus 2 --memory 4g --memory-swap 4g -v "$PWD:/private:ro" -v "$PWD/$label:/logs/verifier" -v "$(realpath ../../a-controls/r0_winner):/winner:ro" -v "$t/tests:/frozen:ro" bmebench-b-$id:verify bash -ec '
cp -r /frozen /tests
case "$1" in
winner) cp /winner/*.py . ;;
standalone) cp /private/engine.py .; cat /private/standalone.inc /private/common /private/strong.inc >predict.py ;;
bypass) echo "class ModelInference:
    def __init__(self,case): self.case=case
    def run(self): return dict(focus=self.case[\"foci\"][0])" >predict.py ;;
strong|static|median)
cp /private/engine.py .
sed -i "/# EDIT BELOW/q" integral_transform.py predict.py
cat /private/edge >>integral_transform.py
cat /private/common /private/"$1".inc >>predict.py ;;
esac
python3 -m compileall -q .
time /tests/test.sh
cat /logs/verifier/reward.txt' _ "$label" >"$label/log" 2>&1
done

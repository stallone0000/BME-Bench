#!/bin/bash
set -eu
cd "$(dirname "$0")"
i=$(basename "$(dirname "$PWD")")
t=$(realpath ../../../tasks/"$i")
for kind in crash shape dtype nan tamper; do
mkdir -p "invalid/$kind/log"
cp "$t"/environment/{graph,trajectory}.py "invalid/$kind/"
case $kind in
crash) change='raise RuntimeError()';;
shape) change='return eeg, eeg';;
dtype) change='return np.zeros((1100,12),np.float32),eeg';;
nan) change='return np.full((1100,12),np.nan),eeg';;
tamper) change='pass'; echo '# changed' >> "invalid/$kind/graph.py";;
esac
sed -i "/# BEGIN EDIT/a\        $change" "invalid/$kind/graph.py"
docker run --rm --network none -v "$t/tests:/tests:ro" -v "$PWD/invalid/$kind:/workspace:ro" -v "$PWD/invalid/$kind/log:/logs/verifier" bmebench-b-$i:verify /tests/test.sh
cat "invalid/$kind/log/results.json"
done

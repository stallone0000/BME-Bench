#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-118-icra-a-synergistic-framework-for-l
for mode in crash nan malformed; do
 case "$mode" in
 crash) code='raise RuntimeError()';;
 nan) code='return frame.prior * np.nan';;
 malformed) code='return frame.prior[1:]';;
 esac
 mkdir -p "$mode"
 docker run --rm --network none --cpus 2 -m 3g -v "$PWD/$mode:/logs/verifier" -v "$PWD/../../../tasks/$id/tests:/frozen:ro" b118-public bash -ec "sed -i 's/return np.zeros_like(frame.prior)/$code/' wbc/cosserat.py; echo '# changed' >> wbc/control_node.py; cp -r /frozen /tests; /tests/test.sh" > "$mode/log" 2>&1
 tail -3 "$mode/log"
done

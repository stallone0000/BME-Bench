#!/bin/bash
set -euo pipefail
A="$(cd "$(dirname "$0")" && pwd)"
cd "$A"
T="$(dirname "$(dirname "$A")")/tasks/$(basename "$A")"
D="bmebench-a-$(basename "$A"):r1"
docker run --rm -m 3g --cpus 2 --network none -e PYTHONPATH=/workspace:/tests -v "$A/audit_contract.py:/audit.py:ro" -v "$T/tests:/tests:ro" "$D" python3 /audit.py | tee r1-evidence/audit.txt
docker run --rm --network none --cpus 2 -m 3g -v "$A/upstream-repo/compress_rtp/utils/get_sparse_plus_low_rank.py:/original.py:ro" -v "$A/audit_upstream.py:/audit.py:ro" -v "$A/a-controls/standalone_bypass/dense.py:/dense.py:ro" -v "$T/tests:/tests:ro" -e PYTHONPATH=/workspace:/tests "$D" python3 /audit.py | tee r1-evidence/upstream.txt

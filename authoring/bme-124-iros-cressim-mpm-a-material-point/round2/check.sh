#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
a=$PWD
id=$(basename "$a")
t=$(cd "../../tasks/$id" && pwd)
(cd "$t/tests" && sha256sum -c "$a/b-controls/independent/freeze.sha256")
(cd round2/unseen && sha256sum -c ../unseen.sha256)
(cd round2/blind && sha256sum -c ../blind.sha256)
(cd "$t" && sha256sum -c "$a/round2/locked.sha256")
python3 repair/audit_fixtures.py round2/unseen round2/blind
docker run --rm --network none --memory=2800m -v "$a/b-controls/independent:/work:ro" -v "$a/round2/dev-results/oracle1.json:/repaired.json:ro" -w /work bmebench-a-$id:dev sh -ec "sed \"s|'oracle','symmetric','archived','strong'|'oracle','/repaired'|\" reproduce.py | python3" |tee round2/reproduce.log
python3 audit_public.py
python3 -B round2/report.py

#!/bin/bash
source "$(dirname "$0")/env.sh"
cd "$a"
python3 r2/check.py
python3 r2/audit.py
python3 audit_public.py
(cd "$t/environment"; sha256sum -c ../tests/fixed.sha256)
(cd "$t"; sha256sum -c "$a/private-files.sha256"; sed -n '/^[0-9a-f]\{64\}  /p' "$a/PUBLIC-HANDOFF.md" | sha256sum -c -)
(cd "$t/tests"; sha256sum -c "$here/wrapped.sha256")
(cd "$here/fresh"; sha256sum -c "$here/fresh.sha256")
cmp b-controls/r1/strong/identify.cpp a-controls/strong_competent_baseline/identify.cpp
for h in constitutive_models.h mpm_rigid_contact.h; do
    cmp b-controls/r1/model/core/"$h" a-controls/strong_competent_baseline/"$h"
done
test "$(grep -c 'Interface OK' r2/smoke.log)" = 2
test -x "$t/solution/solve.sh"
python3 r2/report.py
cat A-STATUS.json

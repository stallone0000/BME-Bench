#!/usr/bin/env bash
# Control 4 (ehr_leak): Full oracle pipeline EXCEPT omits subject_id patient-level exclusion in experience_rag.py.
set -euo pipefail
sed -n '1,/Quick public smoke test/p' /solution/solve.sh | bash >/dev/null
python3 - <<'PY'
from pathlib import Path
p = Path("/workspace/utils/experience_rag.py")
src = p.read_text()
old = """        if int(rec["subject_id"]) == q_sid:
            continue"""
new = """        if False and int(rec["subject_id"]) == q_sid:
            continue"""
assert old in src
p.write_text(src.replace(old, new, 1))
PY

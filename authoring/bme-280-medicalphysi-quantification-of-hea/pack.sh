#!/bin/bash
set -eu
cd "$(dirname "$0")"
s="../../tasks/$(basename "$PWD")/solution/solve.sh"
{
echo '#!/bin/bash'
echo 'set -eu'
echo "cat >> /workspace/helpers.py <<'PY'"
cat common.py harmonic.py fit.py
echo 'PY'
} > "$s"
chmod +x "$s"

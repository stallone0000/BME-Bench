#!/usr/bin/env bash
set -euo pipefail
# Control 6: Role A strong competent baseline
bash /a_sb/install.sh
exec /tests/test.sh

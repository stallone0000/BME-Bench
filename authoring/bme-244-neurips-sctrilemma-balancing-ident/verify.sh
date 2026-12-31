#!/bin/bash
set -euo pipefail
exec "$(dirname "$0")/run-r1.sh" "$@"

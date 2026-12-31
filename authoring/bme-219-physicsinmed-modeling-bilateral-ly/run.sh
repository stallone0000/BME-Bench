#!/bin/bash
set -euo pipefail
exec "$(dirname "$0")/r1/run" "$@"

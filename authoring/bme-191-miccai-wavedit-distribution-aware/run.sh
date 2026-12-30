#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
exec "$a/r2/control.sh" "$@"

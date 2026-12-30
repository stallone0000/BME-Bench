#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
exec "$a/r1/control.sh" "$@"

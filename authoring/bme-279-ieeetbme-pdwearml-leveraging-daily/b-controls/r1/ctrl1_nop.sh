#!/usr/bin/env bash
set -euo pipefail
# Control 1: untouched starter workspace (nop)
exec /tests/test.sh

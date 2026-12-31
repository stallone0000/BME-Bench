#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
  development-*) exec ../run oracle > "$1.log" 2>&1 ;;
  confirmation-*) exec ../run oracle "$PWD/confirmation" > "$1.log" 2>&1 ;;
  *) exec ../run "$1" > "$1.log" 2>&1 ;;
esac

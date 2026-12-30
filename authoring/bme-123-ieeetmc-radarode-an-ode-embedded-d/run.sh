#!/bin/bash
set -eu
exec bash "$(dirname "$(realpath "$0")")/verify2.sh" "${1:-oracle}" "${2:-dev}" "${3:-manual}"

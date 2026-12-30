#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
T="$(realpath ../../tasks/${PWD##*/})"
for c in "$@"; do
 (cd "$T" && sha256sum --quiet -c "$OLDPWD/r3/frozen.sha256")
 case "$c" in
 dev-*) ./r3run.sh oracle "$c" ;;
 stress-*) ./r3run.sh oracle "$c" "$(python3 r3prepare.py stress)" ;;
 *) ./r3run.sh "$c" "$c";;
 esac
 python3 r3show.py "$c" _ _
done

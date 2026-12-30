#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
T="$(realpath ../../tasks/${PWD##*/})"
for c in "$@"; do
 (cd "$T" && sha256sum --quiet -c "$OLDPWD/r2/frozen.sha256")
 case "$c" in
 dev-*) ./r2run.sh oracle "$c" ;;
 stress-*) ./r2run.sh oracle "$c" "$(python3 r2prepare.py stress)" ;;
 *) ./r2run.sh "$c" "$c";;
 esac
 python3 r2show.py "$c" _ _
done

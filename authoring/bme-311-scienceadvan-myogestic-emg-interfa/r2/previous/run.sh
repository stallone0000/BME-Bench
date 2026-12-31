#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$PWD
t=$(dirname "$(dirname "$a")")/tasks/${a##*/}
case "$2" in
  dev) tests="$t/tests";;
  fresh) tests="$a/repair/holdout";;
  original) tests="$a/repair/original";;
  low-dev) tests="$a/repair/legacy-dev";;
  low-fresh) tests="$a/fresh";;
  endpoints) tests="$a/repair/edge";;
  *) echo "Unknown suite $2" >&2; exit 2;;
esac
label=${3:-"$1-$2-$(date +%s%N)"}
./repair/run.sh "$1" "$tests" "$label" >/dev/null
cat "repair/outputs/$label/console.log"

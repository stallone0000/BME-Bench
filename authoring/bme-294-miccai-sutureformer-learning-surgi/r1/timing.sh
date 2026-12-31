#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
cd "$a"
export CORE_PAIR=5,6
for label in dev val; do
  while :; do
      read -r one rest < /proc/loadavg
      printf '%s %s %s\n' "$(date -Is)" "$label" "$one" >> r1/load.log
      if (( ${one%.*} <= 28 )); then break; fi
      sleep 20
  done
  bash r1/retest.sh "bench-$label$1"
done

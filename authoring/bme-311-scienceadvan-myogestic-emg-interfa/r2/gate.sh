#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
 dev|fresh)
   for i in 1 2; do
      ./run.sh oracle "$1" "$1-$i"
      grep -qx '1.0' "results/$1-$i/reward.txt"
   done;;
 controls)
    for c in strong_competent_baseline independent_baseline decoupled_or_static standalone_bypass nop; do
       ./run.sh "$c" dev "$c"
       grep -qx '0.0' "results/$c/reward.txt"
    done;;
 *) exit 1;;
esac

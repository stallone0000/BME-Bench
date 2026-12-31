#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$PWD
t=$PWD/../../tasks/$(basename "$a")
source "$a/env.sh"
mkdir -p "dev-$1"
cd "dev-$1"
ln -sfn "$t/environment/hips.txt" .
ln -sfn "$t/environment/net.npy" .
sed '/^# Compensation extension$/q' "$t/environment/exo_policy.py" > exo_policy.py
if [ "$1" = oracle ]; then cat "$t/solution/adaptation.py"; else cat "$a/a-controls/$1.py"; fi >> exo_policy.py
$py -B "$t/tests/grade.py" "${2:-827139}" | tee result

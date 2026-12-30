#!/bin/bash
set -eu
cd "$(dirname "$0")"
t=../../tasks/${PWD##*/}
python3 handoff.py
sha256sum "$t"/tests/* "$t"/solution/* >logs/release.sha256
bash gate.sh build >/dev/null
for run in oracle1 oracle2 oracle-fresh1 oracle-fresh2 strong_competent_baseline independent; do
 bash gate.sh "$run-release" >/dev/null &
done
bash gate.sh nop-release standalone_bypass-release decoupled_or_static-release >/dev/null &
wait
for run in strong_competent_baseline independent; do
 bash gate.sh "$run-fresh-release" >/dev/null &
done
wait
sha256sum -c logs/release.sha256

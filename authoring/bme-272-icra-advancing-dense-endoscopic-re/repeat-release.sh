#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for label in dev1 dev2 fresh2; do
  seed=dev
  if [[ $label == fresh* ]]; then seed=$(cat runs/r1/final.seed); fi
  ./run-r1.sh oracle "$seed" >runs/r1/release/"$label".json 2>runs/r1/release/"$label".log
  cat runs/r1/release/"$label".log
done

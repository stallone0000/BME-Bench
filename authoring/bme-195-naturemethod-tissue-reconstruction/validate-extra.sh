#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
seed=$(python3 -c 'import json,sys; print(json.load(open("evidence/r1/validation.json"))["validation_seeds"][int(sys.argv[1])-1])' "$1")
for suffix in '' '-repeat';do
 log="evidence/r1/fresh$1$suffix.log"
 ./run.sh oracle "$seed" >"$log" 2>&1
 tail -c 320 "$log"
done

#!/bin/bash
set -eu
cd "$(dirname "$0")"
pair(){
  for n in 1 2; do bash run.sh oracle "verified-$1-$n" "$2"; done
}
pair dev '' &
d=$!
pair holdout 84529031 &
f=$!
for p in $d $f; do wait "$p"; done

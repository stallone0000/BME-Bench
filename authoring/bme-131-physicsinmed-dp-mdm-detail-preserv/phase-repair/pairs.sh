#!/bin/bash
set -eu
cd "$(dirname "$0")"
pair(){
  for n in 1 2; do bash run.sh oracle "fixed-$1-$n" "$2"; done
}
pair dev '' &
d=$!
pair fresh 61489027 &
f=$!
pair blind 9382641 &
b=$!
for p in $d $f $b; do wait "$p"; done

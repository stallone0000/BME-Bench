#!/bin/bash
set -eu
cd "$(dirname "$0")"
seed=$(cat final.seed)
./check.sh oracle "$seed" finalhold1
./check.sh oracle "$seed" finalhold2

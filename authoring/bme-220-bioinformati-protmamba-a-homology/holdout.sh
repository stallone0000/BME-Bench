#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p unseen
cp "../../tasks/${PWD##*/}/tests/"*.{py,sh} unseen/
sed -i "s/^SEED = .*/SEED = $(cat stress_seed)/" unseen/verify.py

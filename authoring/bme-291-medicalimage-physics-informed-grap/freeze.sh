#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
T=../../tasks/$(basename "$PWD")
python3 limits.py | tee runs-r1/dev-margins.txt
./build.sh >runs-r1/build.log 2>&1
python3 audit.py
(cd "$T"; sha256sum environment/*.* environment/transforms/*.py instruction.md task.toml tests/* solution/*) >runs-r1/frozen.sha256
python3 -c 'import secrets;print(100000000+secrets.randbelow(900000000))' >runs-r1/fresh-seed
cat runs-r1/fresh-seed

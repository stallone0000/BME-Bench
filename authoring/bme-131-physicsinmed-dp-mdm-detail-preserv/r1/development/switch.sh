#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
cd "$a/r1"
until [ -e final/blind-2/hashes ] && [ -e final/second-2/hashes ]; do sleep 2; done
mv final larger/previous
mv gate.log larger/previous.log
mv frozen.sha256 larger/previous.sha256
cp gate24.sh run-final.sh
sed -i '/if .*QUICK/d;s/ -e "QUICK=.*" bmebench/ bmebench/' run.sh
sed -i "s/else 3)/else 6)/" margins.py
python3 expand.py
cd "$t"
sha256sum environment/* instruction.md task.toml solution/* tests/* > "$a/r1/frozen.sha256"
python3 - <<'PY' | tee "$a/r1/unseen.seed"
import hashlib
h=hashlib.sha256(open('environment/CONTRACT.md','rb').read()).hexdigest()
print(int(h[:8],16),int(h[8:16],16),sep=',')
PY
docker build --network none -t bmebench-a-$id:r1 environment >"$a/r1/final-build.log" 2>&1
cd "$a/r1"
./run-final.sh >gate.log

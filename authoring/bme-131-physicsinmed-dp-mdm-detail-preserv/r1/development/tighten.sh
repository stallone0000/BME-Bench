#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
cd "$t"
sed -i 's/\.00738/.00728/g;s/\.02080/.02055/g;s/\.00828/.00808/g;s/\.00861/.00881/g;s/\.01929/.01914/g' tests/check.py environment/CONTRACT.md
sha256sum environment/* instruction.md task.toml solution/* tests/* > "$a/r1/freeze4.sha256"
seed=$(python3 -c "import hashlib;print(int(hashlib.sha256(open('environment/CONTRACT.md','rb').read()).hexdigest()[:8],16))")
echo "$seed" | tee "$a/r1/last.seed"
docker build --network none -t bmebench-a-$id:r1 environment >"$a/r1/build4.log" 2>&1
"$a/r1/run.sh" oracle heldout "$seed"

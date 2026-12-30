#!/bin/bash
set -euo pipefail
r=$(dirname "$(realpath "$0")")
a=$(dirname "$r")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:r2
cd "$t"
grep -Fx 'limits=np.ones((5,6))' tests/score.py
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$r:/r:ro" -v "$t:/task" -w /task "$tag" python3 /r/limits.py "$@" | tee "$r/room.log"
tail -6 environment/CONTRACT.md
sha256sum environment/* instruction.md task.toml tests/* solution/* >"$r/freeze.sha256"
docker build -t "$tag" environment >"$r/build.log" 2>&1
python3 -c "import secrets; print(secrets.randbelow(2**31))" >"$r/fresh.seed"
cat "$r/fresh.seed"
docker run --rm --network none "$tag" bash -ec 'uname -m; pwd; ls -la; sha256sum *' >"$r/image.log"
python3 "$r/audit.py"

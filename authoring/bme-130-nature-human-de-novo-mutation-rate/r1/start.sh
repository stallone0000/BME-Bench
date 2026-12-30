#!/bin/bash
set -euo pipefail
r=$(dirname "$(realpath "$0")")
id=$(basename "$(dirname "$r")")
t=$(dirname "$(dirname "$(dirname "$r")")")/tasks/$id
tag=bmebench-a-$id:r1
(cd "$t"; sha256sum -c "$r/freeze.sha256")
docker build --pull=false -t "$tag" "$t/environment" >"$r/build.log" 2>&1
docker run --rm --network none --pull never "$tag" bash -c 'uname -m; cd /workspace; ls -Al; sha256sum *' > "$r/image.log"
"$r/run.sh" oracle dev1 & p1=$!
"$r/run.sh" oracle fresh1 "$(cat "$r/fresh.seed")" & p2=$!
"$r/run.sh" strong_competent_baseline strong & p3=$!
wait "$p1"; wait "$p2"; wait "$p3"
python3 "$r/verify.py" dev1 fresh1 strong

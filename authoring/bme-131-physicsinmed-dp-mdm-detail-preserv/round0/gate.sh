#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:dev
docker build -q --network none -t "$tag" "$t/environment"
docker run --rm --network none --cpus 2 --memory 2800m "$tag" python3 smoke.py
bash "$a/check-extra.sh" | tee "$a/repair/physics.log"
"$a/replay.sh" dev oracle1 oracle2 &
dev=$!
"$a/replay.sh" fresh oracle1 oracle2 &
stress=$!
"$a/replay.sh" dev adaptive strong &
tv=$!
"$a/replay.sh" dev strong_competent_baseline decoupled_or_static &
joint=$!
"$a/replay.sh" dev nop standalone_bypass &
plain=$!
"$a/replay.sh" blind oracle1 oracle2 &
blind=$!
for job in "$dev" "$stress" "$tv" "$joint" "$plain" "$blind"; do wait "$job"; done
python3 "$a/audit.py"
python3 "$a/conclude.py"

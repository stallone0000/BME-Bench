#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
suite=$1
shift
src=$t/tests
if [[ $suite != dev ]]; then src=$PWD/repair/$suite; fi
for kind in "$@"; do
  case "$kind" in
    oracle*) d=$t/solution; script=solve.sh ;;
    old) d=$PWD/repair/old; script=solve.sh ;;
    *) d=$PWD/a-controls/$kind; script=run.sh ;;
  esac
  dest=$PWD/repair/$suite-$kind
  docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 \
      -v "$src":/source:ro -v "$d":/entry:ro \
      "bmebench-a-$id:dev" /bin/bash -euc '
        cp -r /source /tests
        /entry/'"$script"'
        bash /tests/test.sh
        cat /logs/verifier/results.json
        echo reward=$(cat /logs/verifier/reward.txt) peak=$(cat /sys/fs/cgroup/memory.peak) >&2
      ' >"$dest.json" 2>"$dest.log"
  echo "$suite $kind"; cat "$dest.log"
  python3 - "$dest.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(d['counts'],d['cases'][-1])
for n,m in d['families'].items():print(n,*('%.5f'%x for x in m.values()))
PY
done

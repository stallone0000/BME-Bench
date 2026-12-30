#!/bin/bash
# Usage: SET=name bash run.sh mode [mode...]; runs the frozen hidden verifier on one control in a fresh container.
set -u
cd "$(dirname "$0")"
id=bme-118-icra-a-synergistic-framework-for-l
T=$(cd ../../../../tasks/$id && pwd)
for mode in "$@"; do
  dir=${SET:-dev}/$mode
  mkdir -p "$dir"
  docker run --rm --network none --cpus 2 ${CPUSET:+--cpuset-cpus $CPUSET} -m 4g -v "$PWD:/controls:ro" -v "${TESTS:-$T/tests}:/frozen:ro" \
    -v "$T/solution:/solution:ro" bmebench-b-$id:verify bash -c '
    set -e
    mode=$1
    case "$mode" in
      nop) ;;
      oracle) bash /solution/solve.sh >/dev/null ;;
      *) python3 /controls/install.py "$mode" ;;
    esac
    cp -r /frozen /tests
    bash /tests/test.sh >/dev/null
    cat /logs/verifier/grader.log >&2
    cat /sys/fs/cgroup/memory.peak >&2 || true
    cat /logs/verifier/reward.txt >&2
    cat /logs/verifier/results.json' -- "$mode" > "$dir/results.json" 2> "$dir/log"
  echo "== $mode: reward $(tail -1 "$dir/log")"
  python3 - "$dir/results.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print(r['counts'], 'failed families:', [k for k, v in r['families'].items() if not v])
for c in r['cases']:
    if not c['pass']:
        print('  FAIL', c['name'], (c.get('failures') or [])[:3], {k: round(v, 4) for k, v in (c.get('metrics') or {}).items()})
print(' pooled', {k: round(v, 4) for k, v in r.get('pooled', {}).items()})
print(' extremes', {k: round(v, 4) for k, v in r.get('extremes', {}).items()}, 'sec', round(r.get('seconds', -1), 1))
EOF
done

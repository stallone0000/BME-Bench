#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-118-icra-a-synergistic-framework-for-l
for mode in "$@"; do
 dir=${SET:-blind1}/$mode
 mkdir -p "$dir"
 docker run --rm --network none --cpus 2 --cpuset-cpus "${CORES:-6,7}"  -m 3g -v "$PWD:/controls:ro" -v "$PWD/../../../tasks/$id/tests:/frozen:ro" -v "$PWD/../../../tasks/$id/solution:/solution:ro" bmebench-b-$id:verify bash -ec '
 case "$1" in
 winner) cp /controls/round0/*.py wbc/;;
 competent) python3 /controls/competent.py;;
 oracle) bash /solution/solve.sh;;
 tuned) python3 /controls/install.py strong; sed -i "s/\.85/1.02/g;s/gap-5.4/gap-6.7/g;s/2\*D/3*D/g;s/2\*self.last/3*self.last/g" wbc/control_node.py;;
 crash|nan|malformed)
 case "$1" in
 crash) code="raise RuntimeError()";;
 nan) code="return frame.prior * np.nan";;
 malformed) code="return frame.prior[1:]";;
 esac
 sed -i "s/return np.zeros_like(frame.prior)/$code/" wbc/cosserat.py
 echo >> wbc/control_node.py;;
 *) python3 /controls/install.py "$1";;
 esac
 cp -r /frozen /tests
 /tests/test.sh >&2
 cat /logs/verifier/reward.txt /sys/fs/cgroup/memory.peak >&2
 cat /logs/verifier/results.json' -- "$mode" > "$dir/results.json" 2>"$dir/log"
 echo "$mode"; head -6 "$dir/results.json"; tail -2 "$dir/log"
done

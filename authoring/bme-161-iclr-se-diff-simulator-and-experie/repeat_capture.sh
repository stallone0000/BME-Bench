#!/bin/bash
# Independent repeat acquisition of the same subjects and excitation histories.
source "$(dirname "$0")/docker-env.sh"
out="$base/runs/r2/repeat_capture"
mkdir -p "$out"
(cd "$task" && sha256sum -c "$out/../frozen.sha256") > "$out/inputs.log"
sha256sum -c "$out/../controls.sha256" >> "$out/inputs.log"
python3 - "$task/tests/workloads.py" "$out/workloads.py" <<'PY'
from pathlib import Path
import sys
src=Path(sys.argv[1]).read_text()
# Keep the original RNG stream advancing to reproduce physiological paths.
# Generate an independent second observation, missingness mask and probe.
i=src.index("            y_full = _apply_acquisition(")
j=src.index("            visits.append",i)
extra=src[i:j].replace("rng,", "repeat,")
src=src[:j]+"""            repeat = np.random.default_rng([88161507, REGIME_ORDER.index(regime), subject_idx, epoch])
"""+extra+src[j:]
src=src.replace("probe_seed=int(rng.integers(10_000, 999_999_999)),","probe_seed=int(repeat.integers(10_000, 999_999_999)),")
src=src.replace("            visits.append(dict(", "            rng.integers(10_000, 999_999_999)\n            visits.append(dict(")
Path(sys.argv[2]).write_text(src)
PY
container_run -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" -v "$out:/logs/verifier" \
    -v "$out/workloads.py:/tests/workloads.py:ro" "$tag" bash -ec '
    bash /solution/solve.sh
    start=$(date +%s%N)
    timeout 1200 bash /tests/test.sh
    echo elapsed_ns $(($(date +%s%N) - start))
    echo peak_bytes $(cat /sys/fs/cgroup/memory.peak)
    echo reward $(cat /logs/verifier/reward.txt)
    ' >"$out/run.log" 2>&1
cat "$out/run.log"

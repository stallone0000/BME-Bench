#!/bin/bash
# usage: mkvariant.sh DIR [traj_optimizer_source] [extra modules...]
set -eu
T=/data/shared/benchmarks/bme-bench/tasks/bme-140-iros-cr-solver-gpu-accelerated-kin
d=$1; shift
rm -rf "$d"; mkdir -p "$d"; cp -r "$T/environment/arm" "$d/"
if [ $# -ge 1 ]; then
  sed -i '/# TODO implement the calibrated/,$d' "$d/arm/tdcr_robot.py"
  cat >>"$d/arm/tdcr_robot.py" <<'PY'
        command = np.asarray(command, dtype=np.float64)
        w = case['lag'][..., None]
        prev = np.concatenate([command[:1], command[:-1]])
        mix = (1 - w)*command + w*prev
        return np.einsum('...ab,...b->...a', case['gain'], mix) + case['bias']
PY
  cp "$1" "$d/arm/traj_optimizer.py"; shift
  for m in "$@"; do cp "$m" "$d/arm/"; done
fi

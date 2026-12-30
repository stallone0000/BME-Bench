#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
cp "$src"/traj_optimizer.py arm/
sed -i '/        # TODO implement the calibrated response/,$d' arm/tdcr_robot.py
cat >>arm/tdcr_robot.py <<'PY'
        delayed = command[np.maximum(np.arange(len(command))-1, 0)]
        lag = case['lag'][..., None]
        drive = lag * delayed + (1-lag) * command
        return np.einsum('...ij,...j->...i', case['gain'], drive) + case['bias']
PY

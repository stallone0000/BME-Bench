#!/bin/bash
set -eu
src="$(dirname "$(realpath "$0")")"
cd /workspace
cp "$src/adapter.py" adapter.py
sed -i 's/raise NotImplementedError("subject_maps")/from adapter import subject_maps\n        return subject_maps(scan, tuning)/' routers.py
sed -i 's/raise NotImplementedError("calibrate")/from adapter import calibrate\n        return calibrate(localizer)/;s/raise NotImplementedError("recover")/from adapter import recover\n        return recover(scan, maps)/' brain_moe_encoder.py

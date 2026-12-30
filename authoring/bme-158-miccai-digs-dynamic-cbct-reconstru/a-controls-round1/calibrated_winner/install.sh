#!/bin/bash
set -euo pipefail
(cd /control && sha256sum -c SHA256SUMS)
bash /solution/solve.sh
cp -r /control/cbct4d/. /workspace/cbct4d/
sed -i 's/    scene = Scene(input_npz, data_device="cuda", shuffle=False)/    from cbct4d.panel import calibrated_scene\n    Path(output_dir).mkdir(exist_ok=True, parents=True)\n    scene = calibrated_scene(input_npz, output_dir)/' cbct4d/reconstruct.py
grep -q 'scene = calibrated_scene' cbct4d/reconstruct.py

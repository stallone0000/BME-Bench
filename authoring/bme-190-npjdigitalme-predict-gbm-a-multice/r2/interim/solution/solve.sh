#!/bin/sh
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
g++ -std=c++17 -O3 -ffast-math -fPIC -shared "$src/interp.cpp" -o preprocessing/interp.so
python3 - <<'PY'
from pathlib import Path
path = Path('evaluation/evaluate.py')
s = path.read_text()
s = s.replace('ctv_margin: int)', 'ctv_margin: int, spacing)').replace('~(core_segmentation > 0))', '~(core_segmentation > 0), sampling=spacing)')
s = s.replace('mask: np.ndarray | None = None','mask: np.ndarray | None = None, spacing=None')
s = s.replace('generate_distance_fade_mask(binary)', 'generate_distance_fade_mask(binary, spacing)').replace('binary_model_prediction: np.ndarray)', 'binary_model_prediction: np.ndarray, spacing)').replace('edt(~inside)', 'edt(~inside, sampling=spacing)')
s = s.replace('create_standard_plan(core, 15)', 'create_standard_plan(core, 15, spacing)').replace('int(standard.sum()), brain)', 'int(standard.sum()), brain, spacing)')
path.write_text(s)
PY
sed -i '/^    return field(affine)/,$d' preprocessing/norm_ss_coregistration.py
echo "    return refine(pre, post, spacing, field(np.linalg.inv(affine)), baseline, follow, centre)" >> preprocessing/norm_ss_coregistration.py
echo >> preprocessing/norm_ss_coregistration.py
cat "$src/refine.py" >> preprocessing/norm_ss_coregistration.py

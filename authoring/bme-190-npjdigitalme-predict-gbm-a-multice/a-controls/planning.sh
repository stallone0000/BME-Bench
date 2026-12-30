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

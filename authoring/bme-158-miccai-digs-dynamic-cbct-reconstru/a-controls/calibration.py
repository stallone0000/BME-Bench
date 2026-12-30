from pathlib import Path
w=Path(__file__).resolve().parent
task=w.parents[2]/'tasks'/w.parent.name
p=w/'staged_tests/run_verifier.py'
s=(w/'third_lock/tests/run_verifier.py').read_text().replace('SHORT_ARC_MOTION_LIMITS','SHORT_ARC_LIMITS')
s=s.replace('{"tracking_mm": 0.86, "jac_det_mae": 0.015}', '{"tracking_mm": 0.94, "jac_det_mae": 0.015, "preview_peak5": 0.015}')
s=s.replace('HALF_FAN_PROJECTION_LIMIT = 1.32','HALF_FAN_PROJECTION_LIMIT = 1.38')
compile(s,'verifier','exec')
p.write_text(s)
p=task/'environment/CONTRACT.md'
s=(w/'third_lock/CONTRACT.md').read_text().replace('**1.32%**','**1.38%**')
s=s.replace('**0.86 mm** for `tracking_mm` and **0.015** for `jac_det_mae`.', '**0.94 mm** for `tracking_mm`, **0.015** for `jac_det_mae` and **0.015** for `preview_peak5`.')
s=s.replace('The tighter tracking and local volume-change requirements apply jointly to these acquisitions.', 'Each group of five consecutive exposures also covers a larger fraction of the available views in sparse short scans. The tighter tracking, local volume-change and live calibration requirements apply jointly to these acquisitions.')
p.write_text(s)
p=w/'check.py'
s=(w/'third_lock/check.py').read_text().replace('return 1.32','return 1.38').replace('return 0.86','return 0.94').replace("if k=='jac_det_mae': return 0.015","if k in ('jac_det_mae','preview_peak5'): return 0.015")
p.write_text(s)
p=w/'limits.json'
p.write_text('''{
  "vol_rmse_e3": [0.695, 0.9],
  "moving_dssim": [0.072, 0.093],
  "heldout_proj_nrmse_pct": [1.04, 1.89],
  "tracking_mm": [0.795, 1.38],
  "preview_peak5": [0.013, 0.02],
  "jac_det_mae": [0.014, 0.0265]
}
''')
p=w/'inspect.py'
p.write_text(p.read_text().replace('1.32 if','1.38 if').replace("'tracking_mm':.86","'tracking_mm':.94,'preview_peak5':.015"))

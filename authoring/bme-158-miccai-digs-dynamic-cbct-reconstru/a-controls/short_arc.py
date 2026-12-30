from pathlib import Path
import json
w=Path(__file__).resolve().parent
task=w.parents[2]/'tasks'/w.parent.name
p=w/'staged_tests/run_verifier.py'
s=(w/'second_lock/tests/run_verifier.py').read_text()
s=s.replace('def scan_limit(metric, half_fan):', '''SHORT_ARC_MOTION_LIMITS = {"tracking_mm": 0.86, "jac_det_mae": 0.015}


def scan_limit(metric, half_fan, short_arc):
    if short_arc and metric in SHORT_ARC_MOTION_LIMITS:
        return SHORT_ARC_MOTION_LIMITS[metric]''')
s=s.replace('half_fan_flags = []', 'protocol_flags = []').replace('half_fan_flags.append(half_fan)', '''short_arc = bool(float(npz["angles"][-1] - npz["angles"][0]) <= 1.5 * math.pi)
                protocol_flags.append((half_fan, short_arc))
                case_rec["metrics"]["short_arc"] = short_arc''')
s=s.replace('ceiling = scan_limit(metric, half_fan)', 'ceiling = scan_limit(metric, half_fan, short_arc)')
s=s.replace('scan_limit(key, hf) for v, hf in zip(vals, half_fan_flags)', 'scan_limit(key, *flags) for v, flags in zip(vals, protocol_flags)')
assert 'import math' in s and 'half_fan_flags' not in s and s.count('protocol_flags')==3
compile(s,'verifier','exec')
p.write_text(s)
p=task/'environment/CONTRACT.md'
s=(w/'second_lock/CONTRACT.md').read_text()
s=s.replace(' All other per-scan limits are unchanged.', '''

A short arc has `angles[-1] - angles[0] <= 1.5 * pi` in radians. For these scans, the individual ceilings are **0.86 mm** for `tracking_mm` and **0.015** for `jac_det_mae`. Limited angular coverage can hide motion and compression errors from projection checks. The tighter tracking and local volume-change requirements apply jointly to these acquisitions. All other limits, including the pooled limits, apply unchanged across protocols.''')
p.write_text(s)
p=w/'check.py'
s=(w/'second_lock/check.py').read_text().replace("        return limits[k][1]", """        if scans[i]['metrics'].get('short_arc'):
            if k=='tracking_mm': return 0.86
            if k=='jac_det_mae': return 0.015
        return limits[k][1]""")
p.write_text(s)
p=w/'limits.json'
p.write_text('''{
  "vol_rmse_e3": [0.695, 0.9],
  "moving_dssim": [0.072, 0.093],
  "heldout_proj_nrmse_pct": [1.04, 1.89],
  "tracking_mm": [0.77, 1.38],
  "preview_peak5": [0.013, 0.01945],
  "jac_det_mae": [0.0138, 0.0265]
}
''')

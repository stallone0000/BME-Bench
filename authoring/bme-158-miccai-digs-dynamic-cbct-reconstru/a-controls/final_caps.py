from pathlib import Path
import json
w=Path(__file__).resolve().parent
task=w.parents[2]/'tasks'/w.parent.name
p=w/'staged_tests/run_verifier.py'
s=(w/'fourth_lock/tests/run_verifier.py').read_text()
s=s.replace('HALF_FAN_PROJECTION_LIMIT = 1.38', '''HALF_FAN_LIMITS = {"heldout_proj_nrmse_pct": 1.41, "tracking_mm": 1.48, "jac_det_mae": 0.028}''')
s=s.replace('if half_fan and metric == "heldout_proj_nrmse_pct":\n        return HALF_FAN_PROJECTION_LIMIT','if half_fan and metric in HALF_FAN_LIMITS:\n        return HALF_FAN_LIMITS[metric]')
assert 'HALF_FAN_PROJECTION_LIMIT' not in s
compile(s,'verifier','exec')
p.write_text(s)
p=task/'environment/CONTRACT.md'
s=(w/'fourth_lock/CONTRACT.md').read_text().replace('the individual `heldout_proj_nrmse_pct` ceiling is **1.38%**.', 'the individual ceilings are **1.41%** for `heldout_proj_nrmse_pct`, **1.48 mm** for `tracking_mm` and **0.028** for `jac_det_mae`.').replace('background in the whole-image error.', 'background in the whole-image error. Truncation also reduces the number of observations of peripheral anatomy.').replace('All other limits, including the pooled limits, apply unchanged across protocols.', 'If both descriptions apply, use short-arc limits for tracking and determinant error. All remaining limits, including the pooled limits, apply unchanged across protocols.')
p.write_text(s)
p=w/'check.py'
s=(w/'fourth_lock/check.py').read_text().replace("""        if k=='heldout_proj_nrmse_pct' and scans[i]['metrics'].get('half_fan'):
            return 1.38
""","").replace("        return limits[k][1]", """        if scans[i]['metrics'].get('half_fan'):
            return {'tracking_mm':1.48,'jac_det_mae':.028,'heldout_proj_nrmse_pct':1.41}.get(k,limits[k][1])
        return limits[k][1]""")
p.write_text(s)
p=w/'limits.json'
s=(w/'fourth_lock/limits.json').read_text().replace('0.093','0.095')
p.write_text(s)
p=w/'provenance_check.py'
s=p.read_text().replace('HALF_FAN_PROJECTION_LIMIT','HALF_FAN_LIMITS').replace("if fan and key=='heldout_proj_nrmse_pct': expected=1.38", "if fan: expected={'heldout_proj_nrmse_pct':1.41,'tracking_mm':1.48,'jac_det_mae':.028}.get(key,expected)").replace("assert '**1.38%**' in contract","assert '**1.41%**' in contract and '**1.48 mm**' in contract and '**0.028**' in contract")
p.write_text(s)
p=w/'run_progress.py'
s=p.read_text().replace("1.38 if k=='heldout_proj_nrmse_pct' and x['metrics'].get('half_fan') else", "{'heldout_proj_nrmse_pct':1.41,'tracking_mm':1.48,'jac_det_mae':.028}.get(k,b) if x['metrics'].get('half_fan') else")
p.write_text(s)
p=w/'retrospective.py'
s=p.read_text().replace('if key==\'heldout_proj_nrmse_pct\' and i in (5,6): return 1.38',"""if i in (5,6): return {'tracking_mm':1.48,'jac_det_mae':.028,'heldout_proj_nrmse_pct':1.41}.get(key,limits[key][1])""")
p.write_text(s)

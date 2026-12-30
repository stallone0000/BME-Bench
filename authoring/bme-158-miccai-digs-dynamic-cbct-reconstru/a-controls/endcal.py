from pathlib import Path
import json
task=Path('../../../tasks/bme-158-miccai-digs-dynamic-cbct-reconstru')
p=task/'environment/CONTRACT.md'
s=p.read_text().replace('**1.44%**','**1.42%**').replace('**0.030**','**0.029**').replace('**0.015** for `jac_det_mae`','**0.0148** for `jac_det_mae`')
p.write_text(s)
p=task/'tests/run_verifier.py'
s=p.read_text().replace('1.44, "tracking_mm": 1.48, "jac_det_mae": 0.03','1.42, "tracking_mm": 1.48, "jac_det_mae": 0.029').replace('"jac_det_mae": 0.015, "preview_peak5"','"jac_det_mae": 0.0148, "preview_peak5"')
assert '1.42, "tracking_mm"' in s and '0.0148, "preview' in s
p.write_text(s)
for f in ('check.py','run_progress.py','provenance_check.py','retrospective.py'):
    p=Path(f)
    s=p.read_text().replace('1.44','1.42').replace('.030','.029').replace("'jac_det_mae':.015","'jac_det_mae':.0148").replace("if key in ('jac_det_mae','preview_peak5'): return .015","if key=='jac_det_mae': return .0148\n            if key=='preview_peak5': return .015").replace("if k in ('jac_det_mae','preview_peak5'): return 0.015","if k=='jac_det_mae': return 0.0148\n            if k=='preview_peak5': return 0.015").replace("assert contract.count('**0.015**')==2","assert '**0.015**' in contract and '**0.0148**' in contract")
    p.write_text(s)
p=Path('limits.json')
p.write_text(p.read_text().replace('0.0141, 0.0265','0.0137, 0.028').replace('0.795, 1.38','0.795, 1.41').replace('0.695, 0.9','0.695, 0.905'))

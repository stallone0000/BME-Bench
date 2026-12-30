"""Mechanical audit of negative controls after an accuracy-only recalibration."""
from pathlib import Path
import json,runpy
p=Path('/audit')
v=runpy.run_path('/tests/verify.py')
# Calibration-only changes to three caps leave every candidate, input,
# scoring formula and unrounded decision unaltered outside those cells.
raw=(p/'calibration3/verify.py').read_text()
assert raw.replace('0.2840','0.2860').replace('0.3502','0.3620').replace('0.2284','0.2320')==Path('/tests/verify.py').read_text()
earlier=(p/'prefinal/verify.py').read_text()
assert earlier.replace('0.2165','0.2117').replace('0.2794','0.2840')==raw
records={}
for name in ['r0_winner','r0_winner_locked','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']:
 x=json.loads((p/(name+'.json')).read_text())
 assert x['reward']==0
 if not x['families']['source_integrity_and_anti_bypass']['passed']:
  assert name in ('standalone_bypass','nop')
  records[name]={'source_gate':False,'reward':0.0}
  continue
 failed={}
 for i,c in enumerate(x['cases'][-7:]):
  m=c['metrics']
  if 'Location' not in m:
   assert not c['passed']
   continue
  caps=dict(zip(v['AXES'],v['CEILINGS'][i]))
  assert all(abs(m[k]-caps[k])>1e-6 for k in caps)
  over=[k for k in caps if m[k]>caps[k]]
  assert bool(over)==(not c['passed'])
  if over:failed[c['id']]=over
 assert len([k for k in failed if k.startswith('regime_')])>=(1 if name=='r0_winner_locked' else 4)
 records[name]={'over_limit':failed,'reward':0.0}
print(json.dumps(records,indent=2))

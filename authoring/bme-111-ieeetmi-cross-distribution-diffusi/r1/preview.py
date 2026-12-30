from pathlib import Path
import json
for label in ('oracle_dev','oracle_fresh','second','third','fourth','timing_dev','timing_fresh','timing_second','oracle_dev_repeat','oracle_fresh_repeat','r0_winner','strong_competent_baseline','decoupled_or_static','nop','standalone_bypass','lsqr_adapter'):
 d=Path(__file__).resolve().parent/label
 if not (d/'results.json').exists() or not (d/'results.json').stat().st_size: continue
 j=json.loads((d/'results.json').read_text())
 print(label, j['counts']['pass'], round(j['seconds'],2))
 if label in ['oracle_dev','oracle_fresh','second','third','fourth','timing_dev','timing_fresh','timing_second','decoupled_or_static']:
  for n in ('attenuation','temporal','section','calibration','projection'):
   g=[c for c in j['cases'] if c['name']==n]
   print(n,*[(round(max(c['value'] for c in group),9),round(100*(1-max(c['value'] for c in group)/group[0]['limit']),3)) for group in [g[:-1],g[-1:]]])

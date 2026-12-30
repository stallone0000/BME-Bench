from pathlib import Path
import json, sys, statistics
for n in sys.argv[1:]:
 d=json.loads((Path('r1')/n/'results.json').read_text())
 print(n,d.get('elapsed_sec'), d['counts'])
 for k in ['pooled_registration_and_transport_slas','regime_motion','regime_distortion','regime_resection','regime_compound']:
  print(k, [round(c.get('metrics',{}).get('mean',0),6) for c in d['cases'] if c['family']==k])
 rows=[c['metrics'] for c in d['cases'] if 'metrics' in c and 'disp_mm' in c['metrics']]
 if rows:
  for k in rows[0]:
   v=list([r[k] for r in rows])
   print(k,min(v),max(v),round(statistics.mean(v),6),round(statistics.pstdev(v)/statistics.mean(v),3))

from pathlib import Path
import json,sys
for arg in sys.argv[1:]:
 x=json.loads((Path(arg)/'results.json').read_text()); s=x['summary']
 print(arg, x['counts'],s['total_elapsed_sec'])
 for k,d in s['per_recording_ppm'].items():
  print(k,*(round(z,2) for z in d.values()))
 for d in (s['pooled_ppm'],s['worst_recording_ppm']):print(*(round(z,3) for z in d.values()))
 for k,d in s['per_period_ratios'].items():
  for val in d.values():print(*(round(z*f,2) for z,f in zip(val.values(),[141,62.5,53.5,405,41])))

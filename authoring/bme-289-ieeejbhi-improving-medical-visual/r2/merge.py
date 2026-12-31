from pathlib import Path
import json
for n,f in enumerate(('refine','refine2'),1):
 d=json.load(open(f+'.json'))
 k='clutter_anatomy_devices'
 a=json.load(open(f'extra{n}.json'))
 print(a['regimes'])
 v=d['regimes'][k]
 for m in v:
    v[m]=(v[m]+a['regimes'][k][m])/2
    values=[x[m] for x in d['regimes'].values()]
    d['pooled'][m]=sum(values)/6
    d['max_regime'][m]=max(values)
 Path(f'cal{n}.json').write_text(json.dumps({key:d[key] for key in ('pooled','max_regime','regimes')},indent=2))

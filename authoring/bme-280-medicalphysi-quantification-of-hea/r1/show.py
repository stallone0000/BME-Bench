from pathlib import Path
import sys,json
for f in sys.argv[1:]:
 p=Path(__file__).resolve().parent/f/'results.json'
 if not p.exists(): continue
 d=json.loads(p.read_text())
 print(f,d['runtime_sec'],d.get('peak_rss_mib'),d['counts'])
 axes='skin detail target mask area trend'.split()
 for c in d['cases']:
    x=c.get('details',{})
    if 'means' in x:
        print(c['family'].ljust(11),*[f'{x["means"][k]:.6f}' for k in axes],x["max_abs_d"],x["max_protrusion"])
    if 'error' in x: print(x)
 if 'pooled_summary' in d:
    print('pool       ',*[f'{d["pooled_summary"][k]:.6f}' for k in axes])

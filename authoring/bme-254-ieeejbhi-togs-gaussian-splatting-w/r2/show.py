import json,sys
for f in sys.argv[1:]:
 d=json.load(open(f))
 print(f,d['counts'],d['timings'])
 for k,row in d['metrics'].items():
    print(k[:11],*[f"{m['value']:.6f}" for m in row.values()],*[f"{m['headroom_pct']:.1f}" for m in row.values()])
 for c in d['cases']:
    if not c['passed'] and not c['family'].startswith(('pooled','regime')): print(c)

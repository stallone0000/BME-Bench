import json,sys
for f in sys.argv[1:]:
 data=json.load(open(f))
 m=data.get('summary',{})
 print(f,data['counts'],m.get('elapsed_sec'),m.get('hard_violations'))
 for lab, d in [('pooled',m.get('pooled',{})),('worst',{k:v['value'] for k,v in m.get('max_regime',{}).items()}),*m.get('regimes',{}).items()]:
    print(lab[:6],*(f'{v:.6f}' for v in d.values()))
 print([k for k,v in data['families'].items() if v['fail']])
 if 'error' in m:print(m['error'])

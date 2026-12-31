import json,sys
names=['view_err','thin_err','diff_err','width_err','shift_err','quiet_err']
for f in sys.argv[1:]:
 j=json.load(open(f))
 print(f,j['reward'],j['counts'],j['runtime_sec'])
 for k,r in j['regimes'].items():
  if 'means' in r:print(k,*['%.6f'%r['means'][c] for c in names])
  else: print(r)
 if j['pooled']: print('pooled',*['%.6f'%j['pooled'][c]['value'] for c in names])
 print([c for c in j['cases'] if not c['passed'] and 'detail' in c])

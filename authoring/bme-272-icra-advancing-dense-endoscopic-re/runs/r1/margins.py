import json,sys
for f in sys.argv[1:]:
 d=json.load(open(f))
 print(f,d['elapsed_sec'])
 for k,m in d['pooled_metrics'].items():
  w=max(v[k] for v in d['regime_metrics'].values())
  print('%14s  %.7f %.7f  %.2f %.2f'%(k,m,w,100-100*m/d['pooled_limits'][k],100-100*w/d['regime_limits'][k]))

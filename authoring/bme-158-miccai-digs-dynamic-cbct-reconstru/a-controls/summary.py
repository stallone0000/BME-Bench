import json,sys
for path in sys.argv[1:]:
 print(path)
 keys='cli_elapsed_sec vol_rmse_e3 moving_dssim heldout_proj_nrmse_pct tracking_mm preview_peak5 jac_det_mae det_min_all det_max_all'.split()
 rows=[]
 for line in open(path):
  if not line.startswith('{"id": "scan_'):continue
  c=json.loads(line)
  m=c['metrics']
  row=[m.get(k,m.get('preview_mae',0) if k=='preview_peak5' else 0) for k in keys]
  print(c['id'][:7],*('%7.4f'%v for v in row),c.get('error','')[:90])
  rows.append(row)
 for name,fn in [('avg',lambda x:sum(x)/len(x)),('max',max)]: print(name,'   ',*('%7.4f'%fn(v) for v in zip(*rows)))

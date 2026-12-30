from verify_r1 import *
import sys
for arg in sys.argv[1:]:
 d=read(arg)
 print(arg,d['counts'],d['reward'],d.get('elapsed_sec'))
 for k,v in metrics(d).items():print(k,round(v['mean'],6),v['limit'],v['headroom_pct'])
 for k in ['min_j','max_j','max_abs_disp_mm','cov_max_diff','round_trip_mm']:
  print(k,(min if k=='min_j' else max)(r[k] for r in rows(d)))

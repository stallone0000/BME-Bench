import json,sys,collections
for f in sys.argv[1:]:
    try: r=json.load(open(f))
    except Exception as e: print(f,'ERR',e); continue
    s=r.get('summary',{})
    print('==',f, r['counts'], 'reward',r['reward'],'wall',r.get('wall_sec'))
    if s.get('pooled_means'): print('  pooled',{k:round(v,5) for k,v in s['pooled_means'].items()})
    if s.get('pooled_ratios'): print('  ratios',{k:round(v,3) for k,v in s['pooled_ratios'].items()},'maxgrp',round(s.get('max_group_ratio',0),3),s.get('worst_group_check'))
    fam=collections.OrderedDict((k,(v['pass'],v['total'])) for k,v in r['families'].items())
    print('  families',dict(fam))
    nf=[c for c in r['cases'] if not c['passed'] and not c['family'].startswith('group_')]
    for c in nf: print('  FAIL',c['name'],c['detail'][:140])
    gf=[c for c in r['cases'] if not c['passed'] and c['family'].startswith('group_')]
    print('  group-check fails',len(gf))

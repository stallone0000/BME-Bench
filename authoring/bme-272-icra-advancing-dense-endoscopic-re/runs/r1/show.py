import json,sys
for name in sys.argv[1:]:
 d=json.load(open(name))
 print(name,d['reward'],d.get('elapsed_sec'),d['counts'])
 for c in d['cases']:
    if c['family'][:3] not in ('F05','F06') and not c['passed']: print(c)
 keys=list(d.get('pooled_metrics',{}))
 if not keys:continue
 print(keys)
 for k, v in d['regime_metrics'].items(): print(k[:4],' '.join('%8.5f'%v[m] for m in keys))
 print('pool',' '.join('%8.5f'%d['pooled_metrics'][m] for m in keys))
 print('max ',' '.join('%8.5f'%max(v[m] for v in d['regime_metrics'].values()) for m in keys))

import sys,json
for arg in sys.argv[1:]:
 r=json.load(open(arg))
 print(arg,r['counts'],r['resource'])
 axes='field multicoil image detail noise_gain'.split()
 for name in ['Pooled']+list(r['regimes']):
    row=[next(c for c in r['cases'] if c['name']==('pooled_sla_' if name=='Pooled' else 'regime_sla_'+name+'_')+ax)['info'] for ax in axes]
    print(name.ljust(16),*[str(a.get("headroom_pct","-")).rjust(7) for a in row])

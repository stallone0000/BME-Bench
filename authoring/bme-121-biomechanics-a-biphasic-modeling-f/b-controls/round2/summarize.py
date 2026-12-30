import json,sys
from pathlib import Path
here=Path(__file__).parent
axes='geometry flux uptake pressure radial hoop'.split()
names=sys.argv[1:] or sorted(p.name for p in (here/'controls').iterdir())
for name in names:
    p=here/'controls'/name/'results.json'
    try:
        r=json.loads(p.read_text())
    except Exception as e:
        print(name,'NO RESULT',e); continue
    log=(here/'controls'/name/'run.log').read_text().split()
    reward=log[log.index('reward')+1] if 'reward' in log else '?'
    sec=log[log.index('verify_sec')+1] if 'verify_sec' in log else '?'
    fam=r.get('families',{})
    failed=[k for k,v in fam.items() if isinstance(v,dict) and not v['passed']]
    print(f"{name}: reward={reward} pass={r['counts']['pass']}/{r['counts']['total']} verify_sec={sec} peak_kib={r.get('peak_kib')} failed_limits={len(failed)}")
    errs=[(c['name'],c.get('error')) for c in r['cases'] if c.get('error')]
    if errs: print('   errors:',errs[:4],'...' if len(errs)>4 else '')
    if '-v' in sys.argv[0:1] or name in ('oracle','strong_minimax','strong_l2','perfect_minimax','oracle_transfer_latent','latent','prior'):
        for k,v in fam.items():
            if v['value'] is not None:
                print(f"   {k:28s} {v['value']:.4f} / {v['limit']:.3f}  margin {100*(1-v['value']/v['limit']):6.2f}%  {'ok' if v['passed'] else 'FAIL'}")
        for c in r['cases']:
            if 'scores' in c:
                bad=[a for a,s,l in zip(axes,c['scores'],[.835,.685,.795,1.32,1.255,1.175]) if s>l]
                print('   spec',c['name'],c['family'],' '.join(f'{s:.3f}' for s in c['scores']),'rho=%.3f'%c['rho'],'FAIL:'+','.join(bad) if bad else '')

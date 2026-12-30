import json,sys,pathlib
for name in sys.argv[1:]:
    p=pathlib.Path('results/r2')/(name+'.json')
    if not p.exists() or not p.stat().st_size: continue
    d=json.loads(p.read_text())
    print(name,d['reward'],d['counts'],round(d['elapsed_sec'],2))
    for x in d['cases']:
        k=x['name'];r=x['details']
        if 'pooled' in r:print(k,*[round(r[j],5) for j in ('pooled','regime_max','pooled_headroom_pct','regime_headroom_pct')])
        elif 'motion' in r:print(k,x['passed'],r['charge_ok'],*[round(r[j],5) for j in ('target','motion','distal','interim','heat','max_target','max_entrance','max_distal','min_d95','min_v95','elapsed_sec')])
        elif not x['passed'] or 'max_worker_sec' in r or 'mean_target_gy' in r:print(k,str(r)[:300])

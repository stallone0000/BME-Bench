from audit import *
for name in controls+oracles+[x+'_repeat' for x in oracles]:
    try:
        obj=result(name)
    except FileNotFoundError:
        path=logs/name/'run.log'
        lines=path.read_text().splitlines() if path.exists() else []
        print(name,(lines or ['pending'])[-1][:52])
        continue
    print(name, obj['reward'], obj['counts'],[k for k,v in obj['axes'].items() if not v['passed']],*['%.3f'%x for x in resource(obj)])
    if name.startswith('oracle'):
        for key,(lim,val,pct) in headroom(obj).items():
            if pct<15 or pct>24: print('outside band',key, lim,val,pct)

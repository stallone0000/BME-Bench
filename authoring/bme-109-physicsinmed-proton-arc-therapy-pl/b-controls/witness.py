import fields,score,strong,json,numpy as np
from pathlib import Path
for i in [2,7,0,1,3,4,5,6,8,9,10,11]:
    c=fields.phantom(i)
    best=float('inf')
    for seed in [907,1209,216,158,333,902,821,1302,928,521]:
        scope={}
        exec(Path('/private/strong.py').read_text().replace('default_rng(907)',f'default_rng({seed})'),scope)
        p=scope['plan'](c)
        r=score.evaluate(c,p)
        if r['minimum']>=c['floor'] and max(r['ratios'])<best:
            best=max(r['ratios'])
            print(json.dumps(dict(i=i,seed=seed,**r)),flush=True)
        if best<=.85:
            break

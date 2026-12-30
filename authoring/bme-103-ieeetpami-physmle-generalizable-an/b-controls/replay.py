from bench import *
import camera
import sys
import json
saved={c['name']:c for c in json.load(open('/saved.json'))['cases']}
for name in REGIMES:
    for i in range(5):
        key=f'{name}/{i}'
        if saved[key]['pass']: continue
        args,(ref,beats,h)=packet(name,i)
        rgb,b,hr,rr,sat=camera.run(*args)
        e=abs(h[0]-hr)
        assert abs(e.mean()-saved[key]['errors'][3])<1e-12
        assert abs(max(e)-saved[key]['maxima'][0])<1e-12
        j=e.argmax()
        c=C[j]
        clean=camera.__dict__.get('utils')
        from utils import measure
        clean_hr=measure(ref,args[4],C,30.)[1]
        print(key,c,h[0,j],hr[j],max(e),len(beats),len(b),max(abs(clean_hr-h[0])))

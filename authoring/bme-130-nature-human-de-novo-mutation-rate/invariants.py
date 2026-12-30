import tempfile
from pathlib import Path
import numpy as np
from grade import read_result,chromosome
p,_=chromosome(10,0)
assert (~p.valid).any()
t,n=p.valid.shape
def check(case,fn):
    a=np.full((t,n,2),.5)
    b=np.zeros_like(a)
    e=np.zeros((t,n,13))
    e[...,0]=1
    fn(a,b,e)
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'test'
        np.concatenate([v.ravel() for v in (a,b,e)]).tofile(f)
        if case=='truncated':
            with f.open('rb+') as h:
                h.truncate(f.stat().st_size-1)
        try: read_result(f,p)
        except ValueError as exc:
            assert case!='valid'
            print(case,'rejected',exc)
        else:
            assert case=='valid'
            print('valid accepted')
check('valid',lambda a,b,e:None)
check('truncated',lambda a,b,e:None)
check('nonfinite',lambda a,b,e:a.fill(np.nan))
check('bounds',lambda a,b,e:a.fill(-.1))
check('mass',lambda a,b,e:e.fill(.01))
check('boundary',lambda a,b,e:b.fill(.01))
check('mask',lambda a,b,e:e.__setitem__(~p.valid,np.eye(13)[2]))
check('lower',lambda a,b,e:a[0].fill(.9))
def upper(a,b,e):
    a.fill(.1)
    b[1].fill(.3)
check('upper',upper)

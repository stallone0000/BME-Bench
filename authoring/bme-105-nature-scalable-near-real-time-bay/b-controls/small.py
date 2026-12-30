from pathlib import Path
import sys, subprocess, io, concurrent.futures
sys.path.insert(0,'/data/initial')
from reference import *
def measure(args):
 q,level=args
 s=Path('../initial/workloads.py').read_text()
 s=s.replace('!= (w>0)','!= False').replace('.0015*z','.0003*z').replace('2*w+v','1*w+v')
 if level>=1: s=s.replace('a,b=rng.sample(pool,2)','a,b=pool[:2] if len(pool)>level else rng.sample(pool,2)')
 if False: s=s.replace('1.7*z','0.35*z').replace('1.5*z','0.45*z').replace('.28*u','.08*u')
 s=s.replace('int(u>0)','int(d%F < F//2)').replace('.0003*z','.00004*z').replace('1*w+v','0.35*w+v').replace('.36*v','.65*v')
 scope=dict(level=level)
 exec(s,scope)
 f=io.StringIO()
 ref,P=map(np.array,zip(*(evaluate(*d) for d in scope['generate'](q,f))))
 ids=list(map(int,subprocess.check_output(['./panel'],input=f.getvalue().encode()).splitlines()[-1].split()))
 D=len(P); F=len(ids)//4
 vals=score(ref,P,ids)
 ratio=vals/LIMITS[4 if D>=224 else (F-6)//2]
 print(q,level,round(float(max(ratio)),3),ratio.round(2),flush=True)
with concurrent.futures.ProcessPoolExecutor(4) as pool:
 list(pool.map(measure,[(q,l) for l in [2,3,5,6,7,10,12] for q in [0,1]]))

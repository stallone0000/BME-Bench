import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
from reference import generate, score, LIMITS
from workloads import REGIMES

logdir=Path('/logs/verifier')
work=Path(sys.argv[1])
binary=work/'candidate'
axes=['lineage','marker','dispersion','change','covariance']

def limits():
    for key,n in [(resource.RLIMIT_AS,2<<30),(resource.RLIMIT_FSIZE,32<<20),
                  (resource.RLIMIT_CORE,0)]:
        resource.setrlimit(key,(n,n))

def execute(args,timeout,stdin=None,stdout=subprocess.DEVNULL):
    start=time.monotonic()
    subprocess.run(args,cwd='/workspace',stdin=stdin,stdout=stdout,stderr=subprocess.DEVNULL,
                   timeout=timeout,check=True,preexec_fn=limits)
    return time.monotonic()-start

def build():
    execute(['sha256sum','-c','/tests/immutable'],10)
    sources=['driver.cpp']+['core/'+name+'.cpp' for name in
             ['pop_model','generic_tree_prober','ancestral_tree_prober','coalescent','panel']]
    return execute(['g++','-std=c++20','-O3','-ffp-contract=off',*sources,
                    '/tests/guard.cpp','-o',str(binary)],100)

def read_output(stream,d,b,t,f):
    rows=np.empty((d,1+b*t))
    for i in range(d):
        fields=stream.readline(32<<20).split(None,1+b*t)
        if len(fields)!=1+b*t or any(b'_' in field for field in fields):
            raise ValueError('draw row')
        rows[i]=list(map(float,fields))
    if not np.isfinite(rows).all(): raise ValueError('nonfinite')
    fields=stream.readline().split(None,4*f)
    if len(fields)!=4*f or any(not x.isdigit() for x in fields) or stream.read():
        raise ValueError('panel row')
    panel=list(map(int,fields))
    if len(set(panel))!=4*f or max(panel)>=d: raise ValueError('indices')
    return rows[:,0],rows[:,1:].reshape(d,b,t),panel

def quality(case,values,ceilings):
    case['penalties']=values.tolist()
    case['checks'].update(zip(axes,(values<=ceilings).tolist()))

def trial(case,i):
    with (work/'input').open('w+') as inp,(work/'output').open('w+b') as out:
        logs,p,f=generate(i,inp)
        inp.seek(0)
        case['seconds']=execute([str(binary)],30,inp,out)
        out.seek(0)
        l,q,panel=read_output(out,*p.shape,f)
    case['checks']['format']=True
    with np.errstate(over='ignore',invalid='ignore'):
        for key,error,bound in [('density',abs(l-logs).max(),2e-8),
                                ('joint',abs(q-p).max(),2e-9),
                                ('mass',abs(q.sum(1)-1).max(),1e-10),
                                ('range',max(0.,-q.min(),q.max()-1),1e-12)]:
            case[key]=float(error) if np.isfinite(error) else None
            case['checks'][key]=bool(error<=bound)
    quality(case,score(logs,p,f,panel),LIMITS[4 if len(logs)>=224 else (f-6)//2])

def main():
    cases=[dict(name=n,checks={},passed=False) for n in REGIMES+['pooled']]
    result={'cases':cases,'families':{}}
    try:
        result['compile_seconds']=build()
        for i,c in enumerate(cases[:-1]):
            try: trial(c,i)
            except Exception as e:
                c['error']=str(e)[:300]
                c['checks']['format']=False
        if all('penalties' in c for c in cases[:-1]):
            quality(cases[-1],np.mean([c['penalties'] for c in cases[:-1]],0),LIMITS[-1])
    except Exception as e: result['error']=str(e)[:300]
    for c in cases:
        c['passed']=bool(c['checks']) and all(c['checks'].values()) and 'error' not in c
    def counts(flags):
        return dict(total=len(flags),**{'pass':sum(flags),'fail':len(flags)-sum(flags)})
    for key in ['format','density','joint','mass','range']+axes:
        rows=cases if key in axes else cases[:-1]
        result['families'][key]=counts([c['checks'].get(key,False) for c in rows])
    result['counts']=counts([c['passed'] for c in cases])
    result['peak_child_kib']=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    (logdir/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    if result['counts']['fail']==0: (logdir/'reward.txt').write_text('1.0\n')

if __name__=='__main__': main()

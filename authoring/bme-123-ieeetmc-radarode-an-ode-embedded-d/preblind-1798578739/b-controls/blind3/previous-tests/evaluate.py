import hashlib, json, os, subprocess, sys, stat, struct
from pathlib import Path
import numpy as np

root=Path(sys.argv[1])
sys.path.insert(0,'/tests')
from signals import names,record
axes=['R','RR','T','ECG','cycle']
local=[0.94, 1.3, 1.13, 0.015, 0.00285]
pooled=[0.79, 1.1, 0.975, 0.0116, 0.00238]
cases=[]
families={}
def check(f,name,passed,**kw):
    cases.append(dict(family=f,name=name,**{'pass':bool(passed)},**kw))
    families[f]=families.get(f,True) and bool(passed)

def stage():
    root.chmod(0o711)
    for dest in ('candidate/nets','clean/nets'):
        (root/dest).mkdir(parents=True)
    def load(name):
        return {f:h for h,f in (line.split() for line in Path('/tests',name).read_text().splitlines())}
    prefixes=load('prefixes')
    for file,h in load('hashes').items():
        path=Path('/workspace/nets',file)
        st=path.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_size>2**20:
            raise ValueError(file)
        src=clean=path.read_bytes()
        if file in prefixes:
            marker=b'        # EDIT BELOW\n'
            prefix=src[:src.index(marker)+len(marker)]
            h=prefixes[file]
            clean=prefix+b'        pass\n'
        if hashlib.sha256(prefix if file in prefixes else src).hexdigest()!=h:
            raise ValueError(file)
        (root/'candidate/nets'/file).write_bytes(src)
        (root/'clean/nets'/file).write_bytes(clean)
    sys.path.insert(0,str(root/'clean'))

def infer(proc,inputs):
    n=inputs[0].shape[1]
    proc.stdin.write(f'{n}\n'.encode())
    for x in inputs:
        proc.stdin.write(x.tobytes())
    proc.stdin.flush()
    data=proc.stdout.read(776)
    if len(data)!=776:
        raise ValueError('worker stopped')
    rss=struct.unpack('Q',data[:8])[0]
    y=np.frombuffer(data[8:],float).reshape(32,3).copy()
    if rss>=3*1024**2 or not np.isfinite(y).all() or not ((y[:,0]>=0)&(y[:,0]<n)).all() or (np.abs(y[:,1:])>1).any():
        raise ValueError('memory or coordinates')
    return y,rss

def score(truth,y,n,z0,z):
    from nets.readout import assemble
    w0,t0=assemble(truth[:,0],z0,n)
    w,t=assemble(y[:,0],z,n)
    dr=y[:,0]-truth[:,0]
    ratio=z.max(1)/z0.max(1)
    err=[5*np.abs(dr).mean(),5*np.abs(np.diff(dr)).mean(),5*np.abs(t-t0).mean(),
         np.sqrt(np.mean((w-w0)**2)),np.sqrt(np.mean((z-z0)**2))]
    return err,[5*np.abs(dr).max(),5*np.diff(y[:,0]).min(),ratio.min(),ratio.max()]

def limits(f,rows,bounds):
    for axis,v,b in zip(axes,np.mean(rows,axis=0),bounds):
        check(f,axis,v<=b,value=v,limit=b)

def run(proc):
    allrows=[]
    for k,f in enumerate(names):
        from nets.readout import cycles
        rows=[]
        batch=[]
        for i in range(9):
            inputs,target=record(k,i)
            y,rss=infer(proc,inputs)
            batch.append((target,y,inputs[0].shape[1],rss))
        # Batch the independent Euler trajectories across a regime.
        z=cycles(np.vstack([arr for pair in batch for arr in pair[:2]]))
        for i,(target,y,n,rss) in enumerate(batch):
            err,guard=score(target,y,n,*z.reshape(len(batch),2,32,200)[i])
            a,b,c,d=guard
            check(f,str(i),a<=16 and b>=450 and c>=.84 and d<=1.16,errors=err,guards=guard,rss_kib=rss)
            rows.append(err)
        limits(f,rows,local)
        allrows.extend(rows)
    limits('pooled',allrows,pooled)

try:
    stage()
    check('source','immutable',True)
    with subprocess.Popen([sys.executable,'-IB','/tests/run.py'],cwd=root/'candidate',
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            run(proc)
        finally:
            proc.kill()
except Exception as ex:
    check('execution','submission',False,error=str(ex)[:200])
    print(repr(ex))
p=sum(c['pass'] for c in cases)
Path('results.json').write_text(json.dumps(dict(counts={'total':len(cases),'pass':p,'fail':len(cases)-p},
    families=families,cases=cases),allow_nan=False,indent=2))
if p==len(cases)==174:
    Path('reward.txt').write_text('1.0\n')

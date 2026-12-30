import json, os, subprocess, sys, stat, select, shutil
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
from nets.readout import cycles, assemble
from phantom import session, NAMES, SESSIONS

cases=[]
families={}
axes=['R','RR','T','wave','cycle','peak']
peak_kib=0
CEILINGS = [
    [1.34,1.96,1.59,.0184,.00400,.0506],
    [1.31,1.94,1.57,.0183,.00389,.0505],
    [1.34,2.00,1.55,.0201,.00393,.0515],
    [1.33,1.98,1.60,.0178,.00390,.0499],
    [1.30,1.93,1.56,.0182,.00384,.0490],
]

def check(family,name,passed,**data):
    cases.append(dict(family=family,name=name,passed=bool(passed),**data))
    families[family]=families.get(family,True) and bool(passed)

def stage(root):
    dest=root/'nets'
    dest.mkdir()
    for ref in Path('/tests/nets').glob('*.py'):
        src=Path('/workspace/nets')/ref.name
        flags=os.O_NOFOLLOW|os.O_NONBLOCK|os.O_RDONLY
        fd=os.open(src,flags)
        info=os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size>2**20:
            raise ValueError(ref.name)
        with os.fdopen(fd,'rb') as f: data=f.read(2**20+1)
        orig=ref.read_bytes()
        if ref.name in ('decoder.py','ODE_solver.py'):
            marker=b'# EDIT BELOW\n'
            prefix=orig[:orig.index(marker)+len(marker)]
            valid=data.startswith(prefix)
        else: valid=data==orig
        if not valid: raise ValueError('immutable code '+ref.name)
        (dest/ref.name).write_bytes(data)
        (dest/ref.name).chmod(0o644)
    shutil.copyfile('/tests/worker.py',root/'worker.py')
    (root/'worker.py').chmod(0o644)
    dest.chmod(0o755)
    root.chmod(0o755)

class CandidateError(Exception):
    pass

def predict(proc,x,quiet,kernel):
    global peak_kib
    n=x.shape[1]
    proc.stdin.write(f'{n}\n'.encode())
    for a in (x,quiet,kernel): proc.stdin.write(a.tobytes())
    proc.stdin.flush()
    children=Path(f'/proc/{proc.pid}/task/{proc.pid}/children')
    while not select.select([proc.stdout],[],[],.05)[0]:
        for child in children.read_text().split():
            try: rss=int(Path('/proc',child,'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,IndexError): continue
            if rss>=3*2**30:
                os.kill(int(child),9)
                # Consume the supervisor response before sending the next record.
                break
    status,rss,*output=proc.stdout.readline().split()
    peak_kib=max(peak_kib,int(rss))
    if int(status) or int(rss)>=3*2**20: raise CandidateError(f'child status={int(status)} peak_kib={int(rss)}')
    raw=bytes.fromhex(output[0].decode()) if output else b''
    if len(raw)!=289 or raw[:1]!=b'=':
        raise CandidateError(raw[1:265].decode('utf8','replace') or 'missing output')
    return np.frombuffer(raw[1:],dtype='d').copy().reshape(12,3)


def acquire(proc,k,j):
    estimates,refs = [],[]
    start = 0
    for epoch,(x,q,h,truth) in enumerate(session(k,j)):
        y = predict(proc,x,q,h)
        n = x.shape[1]
        valid = (np.isfinite(y).all() and (y[:,0]>=0).all() and (y[:,0]<n).all()
                 and (abs(y[:,1:])<=1).all() and (np.diff(y[:,0])>0).all())
        # Drain the session before reporting bad coordinates.
        estimates.append(y if valid else None)
        refs.append(truth)
        y[:,0] += start
        truth[:,0] += start
        start += n
    if any(y is None for y in estimates):
        raise CandidateError('invalid coordinates')
    y = np.vstack(estimates)
    return y,np.vstack(refs),start


def errors(y,truth,n,z,z0):
    w,t=assemble(y[:,0],z,n)
    w0,t0=assemble(truth[:,0],z0,n)
    dr=y[:,0]-truth[:,0]
    peak=abs(z.max(1)/z0.max(1)-1)
    bounds=[5*abs(dr).max(),5*np.diff(y[:,0]).min(),peak.max()]
    values=[5*abs(dr).mean(),5*abs(np.diff(dr)).mean(),5*abs(t-t0).mean(),
            np.sqrt(np.mean((w-w0)**2)),np.sqrt(np.mean((z-z0)**2)),
            peak.max()]
    return bounds,values

def limits(name,rows,ceilings,expected):
    if len(rows)!=expected:
        for axis,c in zip(axes,ceilings):
            check(name,axis,False,value=None,limit=c,valid_records=len(rows),
                  expected_records=expected,error='incomplete predictions')
        return
    for axis,v,c in zip(axes,np.mean(rows,axis=0),ceilings):
        check(name,axis,v<=c,value=v,limit=c)

def run(root):
    try:
        stage(root)
    except (ValueError,FileNotFoundError,IsADirectoryError) as e:
        check('integrity','sources',False,error=str(e))
        return
    check('integrity','sources',True)
    pooled=[]
    proc=subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=root,user=65534,group=65534,
                          extra_groups=[],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for k,name in enumerate(NAMES):
            rows=[]
            records=[]
            for j in range(SESSIONS):
                try:
                    records.append((j,*acquire(proc,k,j)))
                except CandidateError as e:
                    check(name,str(j),False,error=str(e),metrics=None,bounds=None)
            if records:
                # All ODE trajectories are independent. Batch only the integration.
                zz=cycles(np.vstack([a for _,y,truth,n in records for a in (y,truth)]))
                for (j,y,truth,n),(z,z0) in zip(records,zz.reshape(-1,2,48,200)):
                    b,v=errors(y,truth,n,z,z0)
                    check(name,str(j),b[1]>=450,bounds=b,metrics=v)
                    rows.append(v)
            pooled.extend(rows)
            limits(name,rows,CEILINGS[k],SESSIONS)
        limits('pooled',pooled,CEILINGS[-1],SESSIONS*len(NAMES))
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('worker supervisor exited unsuccessfully')

try: run(Path(sys.argv[1]))
except Exception as e: check('execution','verifier',False,error=repr(e))
passed=sum(c['passed'] for c in cases)
counts=dict(total=len(cases),**{'pass':passed,'fail':len(cases)-passed})
Path('results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases,
    peak_kib=peak_kib),allow_nan=False,indent=2))
Path('reward.txt').write_text('1.0\n' if passed==len(cases)==1+SESSIONS*len(NAMES)+len(axes)*(1+len(NAMES)) else '0.0\n')
print(counts,peak_kib)

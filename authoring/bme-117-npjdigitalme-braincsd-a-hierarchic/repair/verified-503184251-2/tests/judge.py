import sys,os,json,hashlib,subprocess,traceback
from pathlib import Path
import numpy as np
base=Path(__file__).parent
sys.path.insert(0,str(base))
from scans import generate
work=Path(sys.argv[1])
root=Path('/workspace')
axes='Retained Censored Run Windows Change Cohort'.split()
limits={a:np.array(b,float) for a,*b in (line.split() for line in (base/'ceilings').read_text().splitlines())}
def fixed():
    for name,h in [('acquisition','b6edb5b7b6c546b1623035412c13032d42dd2e3e8a4cc753f0121914fdd1e4d5'),('experts','f6c50a65a60847ea824bc84673d2fe05075b95b4bf8a529602432a2378059cd6')]:
        assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest()==h,name
def fc(runs):
    def gram(x):
        a=(x-x.mean(axis=1,keepdims=True)).reshape(-1,160)
        norm=np.linalg.norm(a,axis=0)
        assert np.all(norm>0)
        a/=norm
        return a.T@a
    return np.stack([gram(runs)]+[gram(x) for x in np.split(runs,5,axis=1)])
def rms(x,axis=None):
    return np.sqrt(np.mean(np.square(x),axis=axis))
def score(s,clean,out):
    for a,shape in zip(out,[(200,160)]+[(6,160,160)]*3):
        assert a.shape==shape and a.dtype==np.float64 and np.isfinite(a).all(),'schema or nonfinite'
    x,c,d,e=out
    assert np.max(abs(x))<=10,'series bound'
    b=s['basis']
    assert np.max(abs(x-b@np.linalg.lstsq(b,x,rcond=None)[0]))<=1e-7,'response space'
    assert np.max(abs(c-fc(x[None])))<=1e-7,'Pearson'
    for a in (d,e):
        assert np.max(abs(a))<=1+1e-7 and np.max(abs(a-a.transpose(0,2,1)))<=1e-7,'range/symmetry'
        assert np.max(abs(a.diagonal(axis1=1,axis2=2)-1))<=1e-7,'diagonal'
        assert np.linalg.eigvalsh(a,UPLO='L').min()>=-1e-7,'PSD'
    A=np.eye(6)[s['network']]
    A/=A.sum(0)
    D=d-fc(clean[:1])
    E=e-fc(clean[1:])
    i,j=np.triu_indices(160,1)
    delta=x-clean[0]
    m=s['valid']
    return np.array([rms(delta[m]),rms(delta[~m]),rms(D[0,i,j]),rms(D[1:,i,j]),
                     rms(A.T@np.diff(D[1:],axis=0)@A),rms(E[:,i,j])])
cases=[]
def record(family,name,ok,**extra):
    cases.append(dict(family=family,name=name,passed=bool(ok),**extra))
    (work/'state').write_text(json.dumps(cases))
def main():
    fixed()
    sys.path.append(str(root))
    import acquisition
    rd,wr=os.pipe()
    p=subprocess.Popen([sys.executable,'-IB',str(base/'runner.py'),str(work),str(wr)],
                       stdin=subprocess.PIPE,pass_fds=(wr,),cwd=root)
    os.close(wr)
    metrics=[]
    try:
        for i in [*range(24),0]:
            s,truth,Y,raw=generate(i)
            mask=s['valid']
            signal=np.where(mask,acquisition.calibrate(raw,s['network']),0.)
            assert np.max(abs(signal-np.where(mask,Y,0.)))<1e-10,'calibration'
            np.savez(work/'in.npz',signal=signal,**s)
            p.stdin.write(b'go\n')
            p.stdin.flush()
            assert os.read(rd,1)==b'1','candidate stopped'
            with np.load(work/'out.npz',allow_pickle=False) as f:
                out=[f['arr_'+str(j)] for j in range(4)]
            (work/'out.npz').unlink()
            if len(metrics)==24:
                record('Replay','scan 0',all(np.array_equal(a,b) for a,b in zip(first,out)))
                break
            if not i: first=out
            value=score(s,truth,out)
            metrics.append(value)
            record('R%02d'%(i//2+1),'scan %d'%i,True,errors=value.tolist())
        fixed()
        p.stdin.close()
        assert p.wait()==0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    rows=rms(np.array(metrics).reshape(12,2,6),1)
    for (label,lim),row in zip(limits.items(),[*rows,rms(rows,0)]):
        for name,x,y in zip(axes,row,lim):
            record(label,name,x<=y,error=x,ceiling=y)
if __name__=='__main__':
    try: main()
    except Exception as exc:
        traceback.print_exc()
        record('Execution','validation',False,reason=str(exc)[:300])
        sys.exit(1)

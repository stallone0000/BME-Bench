"""Run submission on observations, then replay the fixed measurement endpoint."""
from pathlib import Path
import hashlib,sys,os,subprocess,tempfile,time
import numpy as np
from scipy.io import loadmat,savemat

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from phantom import cohort,REGIMES,valid

SEED=6485192
POOLED=np.array([.54,.00933,.00446,.00326,.00291])
CEILING=np.array([.615,.0109,.00534,.00382,.00372])
START="488b0144f6a4a7fe6fd47b555fb6d3759944481a39134ca9b2fcde6f308e2b51"
ENTRY='core/jointSpace.m'
MARK=b'% EDIT BELOW\n'

def check(path):
    raw=Path(path).read_bytes()
    if path==ENTRY:
        fixed,marker,edit=raw.partition(MARK)
        assert marker and hashlib.sha256(edit).hexdigest()!=START, 'unchanged recovery'
        return fixed+marker
    return raw

def lock(work):
    for row in (here/'fixed').read_text().splitlines():
        digest,path=row.split()
        content=check(path)
        assert hashlib.sha256(content).hexdigest()==digest, path
        if path==ENTRY:
            content+=b'function U = recover(path)\n error("replay only");\nend\n'
        (work/path).write_bytes(content)

def octave(root,code):
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    subprocess.run(['octave-cli','-qf','--eval','addpath core; '+code],
                   check=True,env=env,cwd=root)

def strain(a,u):
    pos=a['xyz']+u
    deriv=np.einsum('fkq,...fkc->...fqc',a['H'],pos[...,a['faces']-1,:])
    return (np.sum(deriv**2,axis=-1)-1)*.5

geometry=[]
def score(a,truth,u,D,D0):
    ratios=np.array([valid(a['xyz'],a['faces']-1,m) for m in u])
    geometry.append((ratios.min(),ratios.max(),np.linalg.norm(u,axis=-1).max()))
    assert ratios.min()>=.05 and ratios.max()<=2.5, 'surface orientation or stretch'
    assert np.linalg.norm(u,axis=-1).max()<=40, 'motion bound'
    S,T,C=strain(a,u),strain(a,truth),strain(a,a['meanU'])
    delta=abs(T-C)
    pred=abs(S-C)
    hi=delta>=.050
    lo=delta<=.02
    rms=lambda z: np.sqrt(np.mean(z*z))
    return np.array([np.sqrt(np.mean(np.sum((truth-u)**2,axis=-1))),
                     rms(T-S),np.mean(np.maximum(delta-pred,0)[hi]),
                     np.mean(np.maximum(pred-delta,0)[lo]),np.mean(abs(D-D0))])

def run(seed):
    t=time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        (root/'core').mkdir()
        lock(root)
        truths=[]
        meanU=[]
        n=len(REGIMES)
        for i in range(n):
            a,u=cohort(seed,i)
            truths.append(u)
            meanU.append(a["meanU"])
            savemat(root/f'a{i}.mat',a)
        octave('/workspace',f"""
            for k=0:{n-1}
                [U,S,D]=process(sprintf('{root}/a%d.mat',k));
                save('-mat7-binary',sprintf('{root}/o%d.mat',k),'U','S','D');
            end
        """)
        # Build the replay from fresh data after the candidate has returned.
        for i in range(n):
            a,u=cohort(seed,i)
            old=loadmat(root/f'o{i}.mat')
            for name,shape in [('U',u.shape),('S',(len(u),len(a['faces']),3)),
                               ('D',(len(u),len(a['faces'])))]:
                x=old[name]
                assert x.dtype==np.float64 and x.shape==shape and np.isfinite(x).all(),name
            savemat(root/f'r{i}.mat',dict(xyz=a['xyz'],faces=a['faces'],H=a['H'],
                                          estimate=old['U'],trueU=u))
        octave(root,f"""
            for k=0:{n-1}
                file=sprintf('r%d.mat',k);
                ref=load(file);
                [~,~,D0]=process(file,ref.trueU);
                [~,S,D]=process(file,ref.estimate);
                save('-mat7-binary',sprintf('v%d.mat',k),'D','S','D0');
            end
        """)
        results=[]
        for i in range(n):
            a=loadmat(root/f"r{i}.mat")
            a["meanU"]=meanU[i]
            old,new=loadmat(root/f'o{i}.mat'),loadmat(root/f'v{i}.mat')
            for key in ('D','S'):
                assert np.max(abs(old[key]-new[key]))<=1e-8, 'inconsistent endpoint'
            v=score(a,truths[i],old['U'],new['D'],new['D0'])
            print('%02d'%i,*('%.9g'%x for x in v),flush=True)
            results.append(v)
    results=np.array(results)
    avg=results.mean(axis=0)
    print('mean',*('%.10g'%x for x in avg))
    print('max',*('%.10g'%x for x in results.max(axis=0)))
    print("geometry",min(x[0] for x in geometry),max(x[1] for x in geometry),max(x[2] for x in geometry))
    print("failures",(results>CEILING).sum(axis=1).tolist())
    print("seconds",round(time.monotonic()-t,2))
    print('peak_bytes',Path('/sys/fs/cgroup/memory.peak').read_text().strip() if Path('/sys/fs/cgroup/memory.peak').exists() else 'unavailable')
    return np.all(avg<=POOLED) and np.all(results<=CEILING)

if __name__=='__main__':
    sys.exit(0 if run(SEED) else 1)

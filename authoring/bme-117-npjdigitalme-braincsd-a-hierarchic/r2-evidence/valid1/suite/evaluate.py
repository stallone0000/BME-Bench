import hashlib, json, pickle, subprocess, sys
from pathlib import Path
import numpy as np
from phantom import sample,correlations,count,rows as design

base = Path('/tests')
ws = Path('/workspace')
axes = 'Retained Censored Run Windows Change Cohort'.split()
limits = np.loadtxt(base/'limits',usecols=range(1,7))
cases = []
def record(group,name,passed=True,**values):
    cases.append(dict(family=group,name=name,passed=bool(passed),**values))

def integrity():
    for file,sha in [('acquisition','b6edb5b7b6c546b1623035412c13032d42dd2e3e8a4cc753f0121914fdd1e4d5'),
                     ('experts','f6c50a65a60847ea824bc84673d2fe05075b95b4bf8a529602432a2378059cd6')]:
        p = ws/(file+'.py')
        assert not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==sha, file
        assert not (ws/file).exists()
    record('Integration','locked scanner')

def rms(x,axis=None):
    return np.sqrt(np.mean(np.square(x),axis=axis))

def score(scan,truth,subject,cohort,series,raw,final,repeat):
    assert np.max(abs(series))<=10,'range'
    b = scan['basis']
    assert np.max(abs(series-b@np.linalg.lstsq(b,series,rcond=None)[0]))<=1e-7,'projection'
    assert np.max(abs(raw-correlations(series[None])))<=1e-7,'Pearson'
    for m in (final,repeat):
        assert np.max(abs(m))<=1+1e-7,'bounds'
        assert np.max(abs(m.diagonal(axis1=1,axis2=2)-1))<=1e-7,'diagonal'
        assert np.max(abs(m-m.transpose(0,2,1)))<=1e-7,'symmetry'
        assert np.linalg.eigvalsh(m,UPLO='L').min()>=-1e-7,'PSD'
    a = np.eye(6)[scan['network']]
    a /= a.sum(0)
    delta = final-subject
    j,k = np.triu_indices(160,1)
    err,mask = series-truth,scan['valid']
    return [rms(err[mask]),rms(err[~mask]),rms(delta[0,j,k]),rms(delta[1:,j,k]),
            rms(np.diff(delta[1:],axis=0)@a),rms((repeat-cohort)[:,j,k])]

def run():
    integrity()
    import torch
    # Resolve only the locked scanner from the workspace in the scoring process.
    sys.path.append(str(ws))
    import acquisition
    sys.path.pop()
    proc = subprocess.Popen([sys.executable,'-IB',str(base/'invoke.py')],cwd=ws,
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    errors = []
    n = len(design)*count
    assert limits.shape==(len(design)+1,len(axes))
    for i in range(n+1):
        # Round-robin scans allow a rigorous lower bound after one sweep.
        idx = (i % len(design))*count+(i % n)//len(design)
        scan,raw,y,*targets = sample(idx)
        signal = acquisition.calibrate(raw,scan['network'])
        mask = scan['valid']
        signal[~mask] = 0
        calibration = np.max(abs(signal-np.where(mask,y,0)))
        assert calibration<1e-10,'calibration'
        pickle.dump((signal,scan),proc.stdin,protocol=5)
        proc.stdin.flush()
        arrays = []
        for shape in [(200,160)]+[(6,160,160)]*3:
            x = np.frombuffer(proc.stdout.read(int(np.prod(shape))*8),dtype='d').reshape(shape)
            assert np.isfinite(x).all(),'nonfinite'
            arrays.append(x)
        if i==0:
            first = arrays
        if i==n:
            assert all(np.array_equal(x,z) for x,z in zip(first,arrays)),'replay'
            record('Integration','intervening scans replay')
            break
        e = score(scan,*targets,*arrays)
        errors.append(e)
        record('Invariants',f'scan {i}',calibration=calibration,errors=e)
        Path(sys.argv[1]).write_text(json.dumps(cases,allow_nan=False))
        if i+1 == len(design):
            partial = np.zeros((count,len(design),len(axes)))
            partial[0] = errors
            best = rms(partial,0)
            bounds = np.vstack([best,rms(best,0)])
            if np.any(bounds>limits):
                for k,j in zip(*np.where(bounds>limits)):
                    record(f'R{k+1:02}' if k<len(design) else 'Pooled',axes[j],False,
                           lower_bound=bounds[k,j],limit=limits[k,j])
                proc.stdin.close()
                proc.wait()
                return
    proc.stdin.close()
    assert proc.wait()==0,'candidate exited abnormally'
    integrity()
    rows = rms(np.reshape(errors,(count,len(design),6)),0)
    for i,(values,bounds) in enumerate(zip(np.vstack([rows,rms(rows,0)]),limits)):
        for name,x,y in zip(axes,values,bounds):
            record(f'R{i+1:02}' if i<len(design) else 'Pooled',name,x<=y,error=x,limit=y)

try:
    run()
except BaseException as exc:
    record('Evaluation',type(exc).__name__,False,detail=str(exc)[:200])
    import traceback
    traceback.print_exc()
Path(sys.argv[1]).write_text(json.dumps(cases,allow_nan=False))

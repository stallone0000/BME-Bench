import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from phantom import generate, correlations, TV, V

limits = np.array([
    [0.084857, 0.109993, 0.017243, 0.040268, 0.056392, 0.071359],
    [0.092739, 0.130980, 0.019770, 0.046620, 0.064238, 0.074381],
    [0.103249, 0.128625, 0.020439, 0.048271, 0.068019, 0.072084],
    [0.089537, 0.121608, 0.018484, 0.043597, 0.061078, 0.072203],
    [0.092342, 0.117768, 0.018600, 0.043838, 0.061503, 0.073725],
    [0.103311, 0.132003, 0.021309, 0.050539, 0.070240, 0.074753],
    [0.103843, 0.138907, 0.021922, 0.051422, 0.071725, 0.073905],
    [0.097822, 0.131128, 0.020290, 0.048143, 0.067354, 0.074387],
    [0.103086, 0.132034, 0.021755, 0.050823, 0.070901, 0.074811],
    [0.100989, 0.138757, 0.021165, 0.050365, 0.070440, 0.073424],
    [0.097396, 0.128484, 0.020154, 0.047528, 0.066383, 0.073515],
])
axes = 'Retained Censored Run Windows Change Cohort'.split()
rows = ['R%02d'%i for i in range(1,11)]+['Pooled']
def record(group,name,ok,**details):
    print(json.dumps(dict(family=group,name=name,passed=bool(ok),**details),allow_nan=False),flush=True)

def score(outputs,scan,targets):
    series,raw,subject,cohort = outputs
    assert abs(series).max()<=10, 'amplitude'
    basis = scan['basis']
    coeff = np.linalg.lstsq(basis,series,rcond=None)[0]
    assert abs(series-basis@coeff).max()<=1e-7, 'basis'
    assert abs(raw-correlations(series[None])).max()<=1e-7, 'Pearson'
    for a in (subject,cohort):
        assert abs(a).max()<=1+1e-7 and abs(a.diagonal(axis1=1,axis2=2)-1).max()<=1e-7, 'range or diagonal'
        assert abs(a-a.transpose(0,2,1)).max()<=1e-7, 'symmetry'
        assert np.linalg.eigvalsh(a,UPLO='L').min()>=-1e-7, 'PSD'
    X,individual,population = targets
    mask = scan['valid']
    A = np.eye(6)[scan['network']]
    A /= A.sum(0)
    D,E = subject-individual,cohort-population
    upper = np.triu(np.ones((V,V),bool),1)
    return np.array([np.sqrt(np.mean(x*x)) for x in (
        (series-X)[mask],(series-X)[~mask],D[0][upper],D[1:,upper],
        np.sqrt(A.T@(np.diff(D[1:],axis=0)**2)@A),E[:,upper])])

file = Path(sys.argv[1])/'input.npz'
worker = subprocess.Popen([sys.executable,'-IB','-X','pycache_prefix='+str(file.parent/'cache'),str(Path(__file__).with_name('worker.py')),str(file)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def send(command):
    worker.stdin.write(command)
    worker.stdin.flush()

def read(shape):
    buf = worker.stdout.read(int(np.prod(shape))*8)
    assert len(buf)==np.prod(shape)*8, 'model worker exited or returned incomplete data'
    array = np.frombuffer(buf,np.float64).reshape(shape)
    assert np.isfinite(array).all(), 'nonfinite'
    return array

def evaluate():
    errors = np.zeros((10,3,6))
    for sweep in range(3):
        for row in range(10):
            i = row*3+sweep
            scan,raw,Y,targets = generate(i)
            np.savez(file,**scan,**{'echo'+str(k):a for k,a in enumerate(raw)})
            send(b'+')
            assert np.max(abs(read(TV)-Y))<1e-10, 'calibration'
            file.unlink()
            send(b'!')
            outputs = [read(TV)]+[read((6,V,V)) for _ in range(3)]
            errors[row,sweep] = score(outputs,scan,targets)
            if i==0:
                first = outputs
                original = scan,raw,Y
            record(rows[row],'scan%d'%i,True,errors=errors[row,sweep].tolist())
        rms = np.sqrt((errors**2).mean(1))
        values = np.vstack([rms,np.sqrt((rms**2).mean(0))])
        if sweep==0 and np.any(values>limits):
            break
    if sweep==2:
        scan,raw,Y = original
        np.savez(file,**scan,**{'echo'+str(k):a for k,a in enumerate(raw)})
        send(b'+')
        assert abs(read(TV)-Y).max()<1e-10
        file.unlink()
        send(b'!')
        replay = [read(x.shape) for x in first]
        record('Replay','scan0',all(np.array_equal(a,b) for a,b in zip(first,replay)))
    for group,row,ceilings in zip(rows,values,limits):
        for axis,value,limit in zip(axes,row,ceilings):
            if sweep==2 or value>limit:
                record(group,axis,value<=limit,value=value,limit=limit,lower_bound=sweep==0)
    worker.stdin.close()
    assert worker.wait()==0
evaluate()

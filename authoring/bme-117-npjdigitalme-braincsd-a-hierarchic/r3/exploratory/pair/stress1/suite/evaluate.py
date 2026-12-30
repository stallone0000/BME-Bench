import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from phantom import generate, correlations, TV, V

limits = np.array([
    [0.083196, 0.109331, 0.017169, 0.039708, 0.014789, 0.073235],
    [0.090670, 0.128783, 0.019378, 0.044815, 0.016506, 0.073575],
    [0.102834, 0.128636, 0.020417, 0.048308, 0.018501, 0.074629],
    [0.089008, 0.123774, 0.018371, 0.043268, 0.016135, 0.072344],
    [0.093462, 0.117266, 0.018839, 0.043575, 0.016590, 0.073582],
    [0.102667, 0.131173, 0.021896, 0.050978, 0.019229, 0.075162],
    [0.102004, 0.137409, 0.021580, 0.050682, 0.019448, 0.074998],
    [0.098009, 0.130681, 0.020286, 0.047085, 0.018474, 0.074402],
    [0.100891, 0.128878, 0.021506, 0.049856, 0.019227, 0.075109],
    [0.100585, 0.136237, 0.020879, 0.048955, 0.018456, 0.074063],
    [0.096555, 0.127484, 0.020088, 0.046862, 0.017829, 0.074117],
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
        np.diff(D[1:],axis=0)@A,E[:,upper])])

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
    errors = np.zeros((10,2,6))
    for sweep in range(2):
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
    if sweep==1:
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
            if sweep==1 or value>limit:
                record(group,axis,value<=limit,value=value,limit=limit,lower_bound=sweep==0)
    worker.stdin.close()
    assert worker.wait()==0
evaluate()

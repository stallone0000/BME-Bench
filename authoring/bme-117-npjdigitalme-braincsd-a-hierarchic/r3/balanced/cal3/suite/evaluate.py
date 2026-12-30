import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from phantom import generate, correlations, TV, V

limits = np.array([
    [0.084227, 0.110001, 0.017277, 0.040294, 0.056404, 0.070694],
    [0.092315, 0.129298, 0.019805, 0.046779, 0.064566, 0.074726],
    [0.102779, 0.127801, 0.020191, 0.047774, 0.067594, 0.071557],
    [0.088334, 0.122044, 0.018410, 0.043524, 0.060897, 0.072254],
    [0.091670, 0.117575, 0.018366, 0.043493, 0.060996, 0.073017],
    [0.102217, 0.131557, 0.020860, 0.049502, 0.068323, 0.074915],
    [0.102895, 0.138368, 0.021609, 0.050660, 0.070335, 0.073312],
    [0.097217, 0.131846, 0.020001, 0.047606, 0.066689, 0.073932],
    [0.102291, 0.130878, 0.021502, 0.050257, 0.070173, 0.074427],
    [0.100600, 0.137415, 0.021176, 0.050591, 0.070805, 0.073160],
    [0.096674, 0.127960, 0.019970, 0.047173, 0.065848, 0.073213],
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

import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from phantom import generate, correlations, TV, V

limits = np.array([
    [0.083522, 0.109664, 0.017220, 0.039797, 0.014954, 0.073386],
    [0.090541, 0.127587, 0.019293, 0.044769, 0.016507, 0.073860],
    [0.103209, 0.127582, 0.020447, 0.048119, 0.018329, 0.074466],
    [0.089136, 0.123253, 0.018463, 0.043623, 0.016260, 0.072590],
    [0.092945, 0.116721, 0.018751, 0.043416, 0.016176, 0.073601],
    [0.103755, 0.130471, 0.022053, 0.051103, 0.019452, 0.075117],
    [0.101995, 0.137783, 0.021618, 0.050772, 0.019460, 0.075360],
    [0.097584, 0.130935, 0.020188, 0.046771, 0.018321, 0.074793],
    [0.101475, 0.131038, 0.021497, 0.050300, 0.019512, 0.074955],
    [0.099451, 0.135424, 0.020688, 0.048473, 0.018688, 0.073921],
    [0.096587, 0.127309, 0.020078, 0.046851, 0.017840, 0.074210],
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

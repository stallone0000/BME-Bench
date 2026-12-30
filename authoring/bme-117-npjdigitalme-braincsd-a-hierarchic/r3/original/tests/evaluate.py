import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from phantom import generate, correlations, TV, V

limits = np.array([
 [.143676,.232196,.030822,.070104,.025257,.074779],
 [.175609,.348752,.043569,.100342,.036200,.075495],
 [.209191,.309155,.043532,.098781,.035873,.075192],
 [.164196,.300241,.038041,.086819,.031161,.074447],
 [.168314,.259667,.035540,.080753,.028805,.074842],
 [.215008,.345620,.048168,.109339,.040485,.076355],
 [.176668,.294881,.039375,.089727,.032540,.073350]])
axes = 'Retained Censored Run Windows Change Cohort'.split()
rows = ['R%02d'%i for i in range(1,7)]+['Pooled']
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
    errors = np.zeros((6,5,6))
    for sweep in range(5):
        for row in range(6):
            i = row*5+sweep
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
    if sweep==4:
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
            if sweep==4 or value>limit:
                record(group,axis,value<=limit,value=value,limit=limit,lower_bound=sweep==0)
    worker.stdin.close()
    assert worker.wait()==0
evaluate()

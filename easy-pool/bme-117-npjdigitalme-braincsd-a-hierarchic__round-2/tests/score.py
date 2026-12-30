import io
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from simulate import generate, correlations
root = Path('/workspace')
locks = {'acquisition':'b6edb5b7b6c546b1623035412c13032d42dd2e3e8a4cc753f0121914fdd1e4d5',
         'experts':'f6c50a65a60847ea824bc84673d2fe05075b95b4bf8a529602432a2378059cd6'}
limits = np.loadtxt(here/'limits')
names = ['R%02d'%i for i in range(1,11)]+['Pooled']
axes = 'Retained Censored Run Windows Change Cohort'.split()
cases = []
errors = np.zeros((3,10,6))
edges = np.triu_indices(160,1)


def locked():
    for key,digest in locks.items():
        assert hashlib.sha256((root/(key+'.py')).read_bytes()).hexdigest()==digest,key+' changed'


def rms(a):
    return np.sqrt(np.mean(a**2,axis=-1))


def evaluate(scan,truth,outputs):
    x,subject,repeat = truth
    y,raw,s,c = outputs
    assert all(np.isfinite(a).all() for a in outputs),'nonfinite'
    assert abs(y).max() <= 10,'amplitude'
    basis = scan['basis']
    assert abs(y-basis@np.linalg.lstsq(basis,y,rcond=None)[0]).max() <= 1e-7,'response space'
    assert abs(raw-correlations(y[None])).max() <= 1e-7,'Pearson'
    for a in (s,c):
        assert abs(a).max() <= 1+1e-7,'range'
        assert abs(a.diagonal(axis1=1,axis2=2)-1).max() <= 1e-7,'diagonal'
        assert abs(a-a.transpose(0,2,1)).max() <= 1e-7,'symmetry'
        assert np.linalg.eigvalsh(a,UPLO='L').min() >= -1e-7,'PSD'
    d = s-subject
    A = np.eye(6)[scan['network']]
    A /= A.sum(0)
    valid = scan['valid']
    return [rms((y-x)[valid]),rms((y-x)[~valid]),rms(d[0][edges]),
            rms(d[1:][(slice(None),)+edges].ravel()),
            np.sqrt((A.T @ np.diff(d[1:],axis=0)**2 @ A).mean()),
            rms((c-repeat)[(slice(None),)+edges].ravel())]


def run():
    global current
    locked()
    sys.path.append(str(root))
    import acquisition
    for name in locks:
        assert Path(sys.modules[name].__file__).resolve()==root/(name+'.py')
    conn,child = socket.socketpair()
    proc = subprocess.Popen([sys.executable,'-IB','-X','pycache_prefix='+sys.argv[1]+'.cache',here/'model.py',str(child.fileno())],
                            pass_fds=[child.fileno()],cwd=root)
    child.close()
    reader,writer = conn.makefile('rb'),conn.makefile('wb')
    for sweep in range(4):
        for row in range(10 if sweep<3 else 1):
            current = names[row] if sweep<3 else 'Replay'
            i = 3*row+sweep if sweep<3 else 0
            scan,raw,Y,*truth = generate(i)
            y = acquisition.calibrate(raw,scan['network'])
            y[~scan['valid']] = 0
            assert abs(y-np.where(scan['valid'],Y,0)).max()<1e-10,'scanner'
            batch = dict(signal=y,**scan)
            writer.write((json.dumps(list(batch))+'\n').encode())
            for a in batch.values():
                buf = io.BytesIO()
                np.save(buf,a,allow_pickle=False)
                writer.write(len(buf.getbuffer()).to_bytes(8,"little"))
                writer.write(buf.getbuffer())
            writer.flush()
            out = []
            for shape in [(200,160)]+[(6,160,160)]*3:
                data = reader.read(int(np.prod(shape))*8)
                if len(data)!=np.prod(shape)*8:
                    raise RuntimeError('candidate exited or invalid output')
                out.append(np.frombuffer(data,dtype=float).reshape(shape))
            locked()
            if sweep==3:
                assert all(np.array_equal(a,b) for a,b in zip(first,out)),'replay mismatch'
                cases.append(dict(family=current,passed=True))
                return
            if i==0:
                first = out
            errors[sweep,row] = evaluate(scan,truth,out)
            cases.append(dict(family=current,scan=i,passed=True,errors=errors[sweep,row].tolist()))
            print(current,i,errors[sweep,row],flush=True)
        regimes = np.sqrt((errors**2).mean(0))
        scores = np.vstack([regimes,np.sqrt((regimes**2).mean(0))])
        if sweep==2 or (sweep==0 and np.any(scores>limits)):
            for name,values,caps in zip(names,scores,limits):
                for axis,val,cap in zip(axes,values,caps):
                    cases.append(dict(family=name,axis=axis,value=val,limit=cap,
                                      lower_bound=sweep==0,passed=bool(val<=cap)))
            if sweep==0:
                return


current = 'Integrity'
try:
    run()
except Exception as exc:
    import traceback
    traceback.print_exc()
    cases.append(dict(family=current,passed=False,error=str(exc)[:200]))
Path(sys.argv[1]).write_text(json.dumps(cases,allow_nan=False))

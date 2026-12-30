from pathlib import Path
import io
import hashlib
import json
import os
import subprocess
import sys
import numpy as np

tmp = Path(sys.argv[1])
work = Path('/workspace')
code = tmp/'engine'
code.mkdir(mode=0o755)
for line in Path('/tests/fixed.sha256').read_text().splitlines():
    digest,name = line.split()
    contents = (work/name).read_bytes()
    if hashlib.sha256(contents).hexdigest()!=digest:
        raise ValueError(name)
    (code/name).write_bytes(contents)
    (code/name).chmod(0o444)
sys.path[:0] = ['/tests',str(code)]
from scans import REGIMES,exam,linear,replay
from sampler import Sampler

prior = Sampler()
for name in ['leapCT.py','detector.py']:
    src = work/name
    if src.is_symlink() or not src.is_file():
        raise ValueError(name)
    (code/name).write_bytes(src.read_bytes())
    (code/name).chmod(0o444)
home = tmp/'home'
home.mkdir()
os.chown(home,65534,65534)
p = subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=code,
    user=65534,group=65534,extra_groups=[],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL,start_new_session=True,
    env=dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME=str(home),OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''))


def check(value,name):
    if not value:
        raise ValueError(name)


def send(a):
    p.stdin.write(np.asarray(a,dtype='<f8').tobytes())
    p.stdin.flush()


def read(shape):
    size = int(np.prod(shape))*8
    data = p.stdout.read(size)
    check(len(data)==size,'short response')
    a = np.frombuffer(data,dtype='<f8').reshape(shape)
    check(np.isfinite(a).all(),'nonfinite')
    return a


def rms(a):
    return np.sqrt(np.mean(np.square(a)))


def score(i):
    random = np.random.default_rng(813776+i)
    errors,drift,bias,residual = [],[],[],[]
    worst = np.zeros(2)
    for q,X,D,C,H in exam(i):
        if not errors:
            x,b,M = np.zeros_like(X),np.zeros_like(C),np.ones((2,len(C)))
        stream = io.BytesIO()
        np.savez(stream,reference=x,flat=b,memory=M,
                 **{k:v for k,v in q.items() if k not in ('mask','rays')})
        payload = stream.getvalue()
        p.stdin.write(len(payload).to_bytes(8,'little')+payload)
        mask = q['mask']
        locks = ~q['valid'].any(2)
        x = np.zeros_like(X)
        for stage in range(4):
            send(x)
            z,d,b,t,g = [read(s) for s in (X.shape,D.shape,C.shape,(),())]
            check(z.min()>=0 and z.max()<=2.5 and not z[:,~mask].any(),'support')
            check(abs(d).max()<=.4 and np.array_equal(d[locks],q['encoder'][locks]),'drift')
            check(abs(b).max()<=1.5 and t in (0,1) and 0<=g<=1.5,'offset or guidance')
            for adj,(ins,outs) in enumerate(((X.shape,H.shape),(H.shape,X.shape))):
                f = random.standard_normal(ins)
                send(f)
                worst[adj] = max(worst[adj],abs(read(outs)-linear(q,d,f,adj)).max())
            x = prior.advance(z.copy(),mask,stage,int(t),float(g))
        est,M,_ = replay(q,x,d,b,M)
        errors.append((x-X)[:,mask])
        drift.append((d-D).ravel())
        bias.append(b-C)
        residual.append((est-H).ravel())
    e = np.stack(errors)
    cal = np.sqrt(4*rms(np.concatenate(drift))**2+rms(bias)**2+rms(bias[1]-bias[0])**2)
    return [rms(e),rms(e[1]-e[0]),rms(e[:,1]-e[:,0]),cal,rms(np.concatenate(residual))],worst


names = ['attenuation','temporal','section','calibration','projection']
mean_cap = [.000930,.000225,.000423,.001350,.007150]
max_cap = [.001020,.000259,.000510,.001650,.008250]
cases = []
values = []
def save():
    (tmp/'next').write_text(json.dumps(cases,allow_nan=False))
    (tmp/'next').replace(tmp/'scores')

try:
    for i in range(12):
        entry = {'family':REGIMES[i//3],'name':f'exam-{i}','pass':False}
        cases.append(entry)
        save()
        metrics,probes = score(i)
        values.append(metrics)
        entry.update(metrics=dict(zip(names,metrics)),probes=probes.tolist(),
                     **{'pass':bool(np.all(probes<=1e-7) and np.all(np.less_equal(metrics,max_cap)))})
        save()
    p.stdin.close()
    clean = p.stdout.read(1)==b'' and p.wait()==0
    cases.append({'name':'worker exit','family':'execution','pass':clean})
    for n,m,c in zip(names,np.mean(values,0),mean_cap):
        cases.append({'name':n,'family':n,'value':m,'ceiling':c,'pass':bool(m<=c)})
    save()
except Exception as exc:
    if cases:
        cases[-1]['failure'] = str(exc)[:100]
        save()
    raise
finally:
    if p.poll() is None:
        p.kill()
    p.wait()

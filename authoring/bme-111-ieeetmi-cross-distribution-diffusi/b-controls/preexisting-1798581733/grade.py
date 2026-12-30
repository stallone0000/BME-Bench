import hashlib,io,json,os,shutil,subprocess,sys,traceback
from pathlib import Path
import numpy as np

sys.path[:0] = ['/tests',os.getcwd()]
os.umask(0o077)
cases = []
def check(family,name,ok,**details):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},**details))
    Path('checkpoint').write_text(json.dumps(cases,allow_nan=False))
    os.replace('checkpoint','cases')


def prepare():
    root = Path('/workspace')
    worker = Path('engine')
    worker.mkdir()
    for line in Path('/tests/fixed.sha256').read_text().splitlines():
        digest,name = line.split()
        src = root/name
        assert src.is_file() and not src.is_symlink()
        shutil.copyfile(src,name)
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    for name in ['geometry.py','worker.py','sampler.py','models.py','path.py','prior.npy',
                 'leapCT.py','detector.py']:
        src = Path(name) if Path(name).exists() else root/name
        assert src.is_file() and not src.is_symlink()
        shutil.copyfile(src,worker/name)
        (worker/name).chmod(0o644)
    Path.cwd().chmod(0o711)
    worker.chmod(0o755)
    check('integrity','frozen inputs',True)
    return worker


def rms(arr):
    return np.sqrt(np.mean(np.concatenate([x.ravel() for x in arr])**2))


def run(p,prior):
    from scans import examination,project,response,readout,regimes
    rng = np.random.default_rng(238154)
    limits = dict(attenuation=(.00100,.00109),temporal=(.00031,.000347),
                  section=(.000729,.00080),calibration=(.00141,.001795),
                  projection=(.00814,.00880))
    def query(x,shape):
        p.stdin.write(x.astype('<f8',copy=False).tobytes())
        p.stdin.flush()
        return receive(shape)
    def receive(shape):
        a = np.frombuffer(p.stdout.read(8*int(np.prod(shape))),dtype='<f8').reshape(shape)
        if not np.isfinite(a).all():
            raise ValueError('nonfinite response')
        return a
    scores = []
    for g,regime in enumerate(regimes):
        for k in range(3):
            label = f'{regime}/{k}'
            errors,drifts,biases,residuals = [],[],[],[]
            for q,X,D,C,H in examination(g,k):
                if not q['epoch']:
                    memory,reference,flat = np.ones((2,len(C))),np.zeros_like(X),np.zeros_like(C)
                q.update(memory=memory,reference=reference,flat=flat)
                payload = io.BytesIO()
                np.savez(payload,**{i:v for i,v in q.items() if i not in ('mask','rays')})
                raw = payload.getvalue()
                p.stdin.write(len(raw).to_bytes(8,'little')+raw)
                x = np.zeros_like(X)
                locked = ~q['valid'].any(2)
                for stage in range(4):
                    tag = f"{label}/{q['epoch']}/{stage}"
                    z = query(x,X.shape)
                    d,b,t,u = map(receive,[D.shape,C.shape,(),()])
                    ok = (z.min()>=0 and z.max()<=2.5 and not z[:,~q['mask']].any()
                          and abs(d).max()<=.4 and np.array_equal(d[locked],q['encoder'][locked])
                          and abs(b).max()<=1.5 and t in (0,1) and 0<=u<=1.5)
                    check('bounds',tag,ok)
                    if not ok:
                        raise ValueError('stage bounds')
                    f = rng.normal(size=X.shape)
                    y = rng.normal(size=H.shape)
                    forward = response(project(q,f),d)
                    adj = np.stack([(m.T@v.ravel()).reshape(X.shape[1:]) for m,v in
                                    zip(q['rays'],response(y,-d))])
                    for name,probe,target in [('A',f,forward),('AT',y,adj)]:
                        diff = abs(query(probe,target.shape)-target).max()
                        check(name,tag,diff<=1e-7,error=float(diff))
                    x = prior.advance(z,q['mask'],stage,int(t),float(u))
                    assert np.isfinite(x).all()
                reference,flat = x,b
                est,memory,_ = readout(q,x,d,b,memory)
                errors.append((x-X)[:,q['mask']])
                drifts.append(d-D)
                biases.append(b-C)
                residuals.append(est-H)
            scores.append([rms(errors),rms([errors[1]-errors[0]]),rms([v[1]-v[0] for v in errors]),
                           np.sqrt(4*rms(drifts)**2+rms(biases)**2+rms([biases[1]-biases[0]])**2),
                           rms(residuals)])
            for (name,(_,cap)),value in zip(limits.items(),scores[-1]):
                check(regime,label+'/'+name,value<=cap,value=value,limit=cap)
    for (name,(cap,_)),value in zip(limits.items(),np.mean(scores,axis=0)):
        check('pooled',name,value<=cap,value=value,limit=cap)
    p.stdin.close()
    assert not p.stdout.read(1) and p.wait()==0
    check('protocol','complete',True)


try:
    worker = prepare()
    from sampler import Sampler
    prior = Sampler()
    p = subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=worker,user=65534,group=65534,
                         extra_groups=[],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                         env={**os.environ,'HOME':'/nonexistent'})
    try:
        run(p,prior)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
except Exception as exc:
    traceback.print_exc()
    check('protocol','aborted',False,error=type(exc).__name__)

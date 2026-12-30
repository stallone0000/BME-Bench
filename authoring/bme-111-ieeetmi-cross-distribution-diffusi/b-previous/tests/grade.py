import hashlib, io, json, os, shutil, signal, subprocess, sys, threading
from pathlib import Path
import numpy as np

root=Path(sys.argv[1])
workspace=Path('/workspace')
names='attenuation edge change drift stripe projection'.split()
limits=np.array([[.0056,.0052,.00265,.0031,.050,.021],
                 [.0045,.0047,.002,.0017,.026,.018]])
cases=[]
peak=0
def record(name,family,ok,**details):
    cases.append(dict(name=name,family=family,**{'pass':bool(ok)},**details))

def prepare():
    for line in Path('/tests/fixed.sha256').read_text().splitlines():
        digest,name=line.split()
        src=workspace/name
        if src.is_symlink() or not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
        shutil.copyfile(src,root/name)
    sys.path[:0]=['/tests',str(root)]
    for name in ('leapCT.py','detector.py'):
        src=workspace/name
        if src.is_symlink() or not src.is_file():
            raise ValueError(name)
        shutil.copyfile(src,root/name)
    record('integrity','integration',True)

def monitor(proc):
    global peak
    while proc.poll() is None:
        try:
            rss=sum(int(Path(f'/proc/{pid}/statm').read_text().split()[1])
                    for pid in (os.getpid(),proc.pid))*os.sysconf('SC_PAGE_SIZE')
            peak=max(peak,rss)
            if peak>3*1024**3:
                proc.kill()
                return
        except (OSError,IndexError):
            return
        threading.Event().wait(.05)

def evaluate():
    from sampler import Sampler
    from scans import GRID,scan,operator
    prior=Sampler()
    env=dict(PATH=os.environ['PATH'],HOME='/tmp',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    proc=subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=root,env=env,
          user=65534,group=65534,extra_groups=[],stdin=-1,stdout=-1,start_new_session=True)
    threading.Thread(target=monitor,args=(proc,),daemon=True).start()
    def receive(shape):
        buf=proc.stdout.read(int(np.prod(shape))*8)
        x=np.frombuffer(buf,'<f8').reshape(shape)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite')
        return x
    def send(x):
        proc.stdin.write(x.astype('<f8').tobytes())
        proc.stdin.flush()
    scores=[]
    try:
        for i,(family,*_) in enumerate(GRID):
            data,target,D,C,clean=scan(i)
            buf=io.BytesIO()
            np.savez(buf,**{k:v for k,v in data.items() if k not in ('rays','mask')})
            payload=buf.getvalue()
            proc.stdin.write(len(payload).to_bytes(8,'little')+payload)
            x=np.zeros_like(target)
            mask=data['mask']
            lock=~data['valid'].any(-1)
            rng=np.random.default_rng(85017+i)
            for stage in range(4):
                send(x)
                z,d,b,t,g=map(receive,(target.shape,D.shape,C.shape,(),()))
                valid=((z>=0).all() and (z<=2.5).all() and not z[:,~mask].any()
                       and (abs(d)<=.4).all() and (abs(b)<=1.5).all()
                       and np.array_equal(d[lock],data['encoder'][lock])
                       and t in (0,1) and 0<=g<=1.5)
                record(f'{i}.{stage}.bounds',family,valid)
                if not valid:
                    raise ValueError('bounds')
                for tr in (False,True):
                    probe=rng.standard_normal(clean.shape if tr else target.shape)
                    send(probe)
                    ref=operator(data,d,probe,tr)
                    err=float(abs(receive(ref.shape)-ref).max())
                    record(f'{i}.{stage}.'+('AT' if tr else 'A'),family,err<=1e-7,error=err)
                x=prior.advance(z,mask,stage,int(t),float(g))
            e=x-target
            errors=[e[:,mask],np.hstack([np.diff(e,axis=j).ravel() for j in (1,2)]),
                    (e[1]-e[0])[mask],d-D,b-C,operator(data,d,x)+b-clean]
            scores.append([float(np.sqrt(np.mean(v*v))) for v in errors])
            for key,value,cap in zip(names,scores[-1],limits[0]):
                record(f'{i}.{key}',family,value<=cap,value=value,limit=cap)
        proc.stdin.close()
        if proc.stdout.read(1) or proc.wait()!=0:
            raise ValueError('worker exit')
        record('worker','integration',peak<=3*1024**3,peak_bytes=peak)
        for key,value,cap in zip(names,np.mean(scores,0),limits[1]):
            record(key,'pooled',value<=cap,value=value,limit=cap)
    finally:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

try:
    prepare()
    evaluate()
except Exception as exc:
    import traceback
    traceback.print_exc()
    record('execution','integration',False,reason=type(exc).__name__,peak_bytes=peak)

def counts(rows):
    p=sum(c['pass'] for c in rows)
    return {'total':len(rows),'pass':p,'fail':len(rows)-p}
families={f:counts([c for c in cases if c['family']==f]) for f in sorted(set(c['family'] for c in cases))}
report=dict(counts=counts(cases),families=families,cases=cases)
Path('results.json').write_text(json.dumps(report,allow_nan=False))
Path('reward.txt').write_text('0.0\n' if report['counts']['fail'] else '1.0\n')

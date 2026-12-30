import tempfile
import hashlib, io, json, os, signal, stat, subprocess, sys, time
from pathlib import Path
import numpy as np
from scans import make, metrics, axes, protocols, regimes, limits

root = Path('/logs/verifier')
work = Path(sys.argv[1])
worker = Path('/tests/worker.py').read_text()
cap = 3*1024**3
cases = []
def record(name,passed,**kw):
    cases.append(dict(name=name,passed=bool(passed),**kw))

def stage():
    hashes = dict(engine='fad98f2171e8bd1ae746875dde2a0fa5c2e2be73c463fcf63f1a8a277574f088',
                  physics='8aaa66f0c16c7fbf76d80e262f5a5391459b8d86efd1d0be86fafd73a064f8e1',
                  SAKE='f375e7512e2d97b04b5e7fcb21201b46182672327b207565969c9cd69f86e4c6',
                  sampling='4a2fb60bc2f6917c2ba0f867c331ff28103ba2abc16cd5a323a60e8cd697066e')
    for name,digest in hashes.items():
        f = Path('/workspace',name+'.py')
        st = f.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_size>1048576: raise ValueError(name)
        data = f.read_bytes()
        prefix = data
        if name in ('sampling','SAKE'):
            a,b,_ = data.partition(b'# Editable implementation below\n')
            prefix = a+b
        if hashlib.sha256(prefix).hexdigest()!=digest: raise ValueError(name)
        dest = work/f.name
        dest.write_bytes(data)
        dest.chmod(0o444)
    work.chmod(0o555)

def memory():
    base = Path('/sys/fs/cgroup')
    stats = dict(line.split() for line in (base/'memory.stat').read_text().splitlines())
    return int((base/'memory.current').read_text())-int(stats['inactive_file'])

def run(train):
    buf = tempfile.TemporaryFile()
    np.savez(buf,**train)
    buf.seek(0)
    read,write = os.pipe()
    os.set_blocking(read,False)
    env = dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME=str(work),OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',BLIS_NUM_THREADS='1')
    start = time.monotonic()
    p = subprocess.Popen([sys.executable,'-IB','-c',worker,str(write)],cwd=work,env=env,
                         pass_fds=(write,),stdin=buf,stdout=subprocess.PIPE,
                         user=65534,group=65534,extra_groups=[],start_new_session=True)
    os.close(write)
    output = bytearray()
    size = train['shot'].size*8
    expected = size+4*train['nav'].shape[1]*3*8+8
    peak = rss = 0
    buf.close()
    try:
        while True:
            peak = max(peak,memory())
            try:
                status = Path('/proc/%d/status'%p.pid).read_text()
                if 'VmHWM:' in status: rss = max(rss,int(status.split('VmHWM:')[1].split()[0])*1024)
            except FileNotFoundError: pass
            if max(peak,rss)>=cap: raise MemoryError
            while len(output)<=expected:
                try: block = os.read(read,expected+1-len(output))
                except BlockingIOError: break
                if not block: break
                output.extend(block)
            if len(output)>expected: raise ValueError('overflow')
            try:
                stdout,_ = p.communicate(timeout=.025)
                output.extend(os.read(read,expected+1-len(output)) or b'')
                break
            except subprocess.TimeoutExpired as err:
                if err.output: raise ValueError('stdout')
    finally:
        try: os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        p.wait()
        os.close(read)
    if stdout or p.returncode or len(output)!=expected: raise ValueError('worker exit %s'%p.returncode)
    rss = max(rss,int(np.frombuffer(output[-8:],'i8')[0])*1024)
    if rss>=cap: raise MemoryError
    z = np.frombuffer(output[:size],'c8').reshape(train['shot'].shape)
    params = np.frombuffer(output[size:-8],'f8').reshape(4,-1,3)
    if not (np.isfinite(z).all() and np.isfinite(params).all() and (params[:,0]==0).all()
            and (abs(params)<=[1.5,2,2]).all()): raise ValueError('output')
    return z,params,dict(seconds=time.monotonic()-start,rss=rss,working_set=peak)

def main():
    stage()
    record('integrity',True)
    scores = []
    first = None
    for i in [*range(24),0]:
        train,truth = make(i)
        z,p,stats = run(train)
        raw = z.tobytes()+p.tobytes()
        if first is None: first = raw
        elif i==0:
            record('replay',raw==first,**stats)
            break
        m = metrics(train,truth,z,p)
        if not np.isfinite(m).all(): raise ValueError('nonfinite metric')
        scores.append(m)
        record('train-%02d'%i,np.all(m<=limits[1+i//6]),protocol=protocols[i//6],
               regime=regimes[i%6],metrics=dict(zip(axes,m.tolist())),**stats)
    avg = np.mean(scores,axis=0)
    record('mean',np.all(avg<=limits[0]),metrics=dict(zip(axes,avg.tolist())))

try: main()
except Exception as err:
    record('execution',False,error=repr(err))
families = {}
for group in protocols+regimes+['integrity','replay','mean']:
    rows = [r for r in cases if group in (r.get('protocol'),r.get('regime'),r['name'])]
    n = 6 if group in protocols else 4 if group in regimes else 1
    ok = sum(r['passed'] for r in rows)
    families[group] = {'total':n,'pass':ok,'fail':n-ok}
passed = sum(r['passed'] for r in cases)
total = 27
if len(cases)<total:
    cases.extend(dict(name='blocked-%02d'%j,passed=False) for j in range(len(cases),total))
(root/'results.json').write_text(json.dumps(dict(counts={'total':total,'pass':passed,'fail':total-passed},
                                               families=families,cases=cases),indent=2))
(root/'reward.txt').write_text('1.0\n' if passed==total else '0.0\n')

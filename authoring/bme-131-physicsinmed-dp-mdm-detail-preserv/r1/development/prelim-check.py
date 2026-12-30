import hashlib, json, os, signal, stat, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from scans import acquire, errors, GROUPS, REPLICAS

start=time.monotonic()
names='Complex Detail Unseen Decay Calibration Inlier'.split()
mean = [.00550, .01970, .01660, .00785, .00624, .01710]
worst = {
    'stagger': [.00545, .01955, .01595, .00738, .00645, .01520],
    'lines':   [.00565, .02110, .01635, .00878, .00656, .01770],
    'late':    [.00548, .01845, .02010, .00812, .00606, .01390],
    'bursts':  [.00620, .02275, .01753, .00877, .00735, .02230],
}
hashes=dict(engine='fad98f2171e8bd1ae746875dde2a0fa5c2e2be73c463fcf63f1a8a277574f088',
 physics='8aaa66f0c16c7fbf76d80e262f5a5391459b8d86efd1d0be86fafd73a064f8e1',
 sampling='4a2fb60bc2f6917c2ba0f867c331ff28103ba2abc16cd5a323a60e8cd697066e',
 SAKE='f375e7512e2d97b04b5e7fcb21201b46182672327b207565969c9cd69f86e4c6')
root=Path(sys.argv[1])
logs=Path('/logs/verifier')
cases=[]
def record(family,key,fail,**info):
    cases.append(dict(family=family,id=key,passed=not fail,failures=fail,**info))
def stage():
    marker=b'# Editable implementation below\n'
    for mod,digest in hashes.items():
        path=Path('/workspace')/(mod+'.py')
        st=path.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_size>2**20:
            raise ValueError(mod+' file')
        data=path.read_bytes()
        fixed=data if mod in ('engine','physics') else data[:data.index(marker)+len(marker)]
        if hashlib.sha256(fixed).hexdigest()!=digest:
            raise ValueError(mod+' integrity')
        target=root/path.name
        target.write_bytes(data)
        target.chmod(0o444)
    root.chmod(0o555)

def run(scan):
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as err:
        np.savez(inp,**scan)
        inp.seek(0)
        fd=out.fileno()
        proc=subprocess.Popen([sys.executable,'-IB','/tests/worker.py',str(fd)],
            cwd=root,stdin=inp,stdout=stdout,stderr=err,pass_fds=(fd,),
            user=65534,group=65534,extra_groups=[],start_new_session=True)
        peak=0
        # Harbor enforces the full suite deadline. Poll only for resource limits.
        try:
            while proc.poll() is None:
                try:
                    status=Path('/proc/%s/status'%proc.pid).read_text()
                    peak=max(peak,next((int(l.split()[1]) for l in status.splitlines() if l.startswith('VmHWM:')),0))
                except OSError:
                    pass
                mem=Path("/sys/fs/cgroup/memory.current")
                if mem.exists():
                    stats=dict(line.split() for line in mem.with_name("memory.stat").read_text().splitlines())
                    if int(mem.read_text())-int(stats.get("inactive_file",0))>=3*1024**3:
                        raise ValueError("container memory")
                if peak>=3*1024**2:
                    raise ValueError('memory')
                time.sleep(.05)
        finally:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
        if proc.returncode:
            err.seek(0)
            raise ValueError('worker %s '%proc.returncode+err.read().decode(errors='replace')[-350:])
        if os.fstat(stdout.fileno()).st_size: raise ValueError('stdout')
        out.seek(0)
        raw=out.read()
    n=scan['shot'].size*8
    z=np.frombuffer(raw[:n],'<c8').reshape(scan['shot'].shape).astype('complex128')
    p=np.frombuffer(raw[n:],'<f8').reshape(*scan['nav'].shape[:2],3)
    if not (np.isfinite(z).all() and np.isfinite(p).all() and (p[:,0]==0).all()
            and (abs(p)<=[1.5,2,2]).all()):
        raise ValueError('invalid return')
    return raw,z,p,peak

def main():
    stage()
    values=[]
    for group in GROUPS:
        for j in range(REPLICAS):
            key=group+str(j)
            try:
                scan,truth=acquire(group,j)
                raw,z,p,peak=run(scan)
                metrics=errors(scan,truth,z,p)
                if not np.isfinite(metrics).all(): raise ValueError('nonfinite')
                values.append(metrics)
                fail=[k for k,x,y in zip(names,metrics,worst[group]) if x>y]
                record(group,key,fail,metrics=dict(zip(names,metrics)),peak_KiB=peak,digest=hashlib.sha256(raw).hexdigest())
            except Exception as exc:
                record(group,key,[str(exc)])
                continue
            if key=='stagger1':
                try:
                    record('repeat',key,[] if run(scan)[0]==raw else ['bytes'])
                except Exception as exc:
                    record('repeat',key,[str(exc)])
    if len(values)==len(GROUPS)*REPLICAS:
        mu=np.mean(values,0)[:6]
        record('aggregate','mean',[k for k,x,y in zip(names,mu,mean) if x>y],
               metrics=dict(zip(names,mu)))
    else: record('aggregate','mean',['incomplete'])

def counts(rows):
    n=len(rows)
    p=sum(r['passed'] for r in rows)
    return {'total':n,'pass':p,'fail':n-p}
try: main()
except Exception as exc: record('submission','integrity',[str(exc)])
families={g:counts([r for r in cases if r['family']==g]) for g in sorted({r['family'] for r in cases})}
result=dict(counts=counts(cases),families=families,cases=cases,seconds=time.monotonic()-start)
(logs/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if len(cases)==len(GROUPS)*REPLICAS+2 and all(r['passed'] for r in cases):
    (logs/'reward.txt').write_text('1.0\n')

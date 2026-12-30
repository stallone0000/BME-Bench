import sys, subprocess, os, json, io, tempfile, time, signal, hashlib, stat
from pathlib import Path
import numpy as np
sys.path.insert(0,'/tests')
from scans import REGIMES, create, score, MAX, MEAN, NAMES

deadline = time.monotonic()+582
root = Path(sys.argv[1])
hashes = dict(engine='528b7c70ca07d028d07b6f621fae8c7c187d223981e89172cc1601ffc8ffa0db',
    physics='8aaa66f0c16c7fbf76d80e262f5a5391459b8d86efd1d0be86fafd73a064f8e1',
    sampling='4a2fb60bc2f6917c2ba0f867c331ff28103ba2abc16cd5a323a60e8cd697066e',
    SAKE='f375e7512e2d97b04b5e7fcb21201b46182672327b207565969c9cd69f86e4c6')
def stage():
    for name,digest in hashes.items():
        path = Path('/workspace')/(name+'.py')
        info = path.lstat()
        assert stat.S_ISREG(info.st_mode) and info.st_size<=1048576, name
        data = path.read_bytes()
        prefix = data
        if name in ('sampling','SAKE'):
            marker = b'# Editable implementation below\n'
            prefix = data[:data.index(marker)+len(marker)]
        assert hashlib.sha256(prefix).hexdigest()==digest,name
        (root/path.name).write_bytes(data)
        (root/path.name).chmod(0o444)
    root.chmod(0o555)

worker = Path('/tests/worker.py').read_text()
def run(scan):
    buf = io.BytesIO()
    np.savez(buf,**scan)
    n = scan['shot'].size
    size = n*8+24*len(scan['nav'])
    remaining = deadline-time.monotonic()
    if remaining<=0:
        raise TimeoutError()
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as stdout:
        proc = subprocess.Popen([sys.executable,'-IB','-c',worker,str(root),str(output.fileno())],
            user=65534,group=65534,extra_groups=[],cwd=root,pass_fds=(output.fileno(),),
            start_new_session=True,stdin=subprocess.PIPE,stdout=stdout,stderr=subprocess.DEVNULL,
            env=dict(PATH=os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        try:
            proc.communicate(buf.getvalue(),timeout=remaining)
        finally:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        assert proc.returncode==0, 'worker exit %d'%proc.returncode
        assert not stdout.tell(),'stdout'
        output.seek(0)
        raw = output.read(size+9)
        assert len(raw)==size+8
        rss = int.from_bytes(raw[size:],'little')
        assert rss < 3*1024**2,'memory'
        z = np.frombuffer(raw,'c8',n).reshape(scan['shot'].shape)
        p = np.frombuffer(raw,'f8',offset=n*8,count=3*len(scan['nav'])).reshape(-1,3)
        assert np.isfinite(z).all() and np.isfinite(p).all()
        return z,p,rss

cases = []
def record(name,family,ok,**data):
    cases.append(dict(name=name,family=family,**{'pass':bool(ok)},**data))

def evaluate():
    stage()
    record('modules','integration',True)
    scores = []
    for family,specs in REGIMES.items():
        for spec in specs:
            i = len(scores)
            scan,truth = create(i,family,spec)
            z,p,rss = run(scan)
            values = score(scan,truth,z,p)
            assert np.isfinite(values).all()
            scores.append(values)
            record('scan-%02d'%i,family,np.all(values<=MAX),metrics=dict(zip(NAMES,values)),
                   output_sha256=hashlib.sha256(z.tobytes()+p.tobytes()).hexdigest(),
                   failed=[name for name,v,m in zip(NAMES,values,MAX) if v>m],rss_kib=rss)
            if i==5:
                z2,p2,_ = run(scan)
                record('fresh-repeat','integration',z.tobytes()==z2.tobytes() and p.tobytes()==p2.tobytes())
    for key,v,m in zip(NAMES,np.mean(scores,axis=0),MEAN):
        record(key,'means',v<=m,value=v,limit=m)

try:
    evaluate()
except Exception as exc:
    record('execution','integration',False,error=type(exc).__name__+' '+str(exc)[:120])
def counts(rows):
    passed = sum(row['pass'] for row in rows)
    return {'total':len(rows),'pass':passed,'fail':len(rows)-passed}
summary = counts(cases)
families = {f:counts([r for r in cases if r['family']==f]) for f in [*REGIMES,'integration','means']}
Path('results.json').write_text(json.dumps(dict(counts=summary,families=families,cases=cases),indent=2)+'\n')
if summary['fail']==0 and len(cases)==sum(map(len,REGIMES.values()))+len(MEAN)+2:
    Path('reward.txt').write_text('1.0\n')

import hashlib
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0,'/tests')
from phantom import heart, maps, REGIMES

AXES = ['material','baseline','paced','peaks','false_accept','miss']
POOL = [1.007,.222,.235,.26,1.85,1.55]
MAX = [2.23,.64,.77,1.07,4.35,4.90]
LOG = Path('/logs/verifier')
cases = []
families = {}


def record(name,family,errors,**detail):
    cases.append(dict(name=name,family=family,passed=not errors,errors=errors,**detail))
    count = families.setdefault(family,dict(total=0,passed=0))
    count['total'] += 1
    count['passed'] += int(not errors)


def grade(c,truth,out):
    focus,d,y,coef,t = truth
    def get(key,shape,integer=False):
        v = out[key]
        if v.shape!=shape or v.dtype.kind not in 'iuf' or not np.isfinite(v).all():
            raise ValueError(key)
        if integer and not np.equal(v,np.trunc(v)).all():
            raise ValueError(key)
        return v.astype(float)
    f = int(get('focus',(),True))
    lead = int(get('lead',(),True))
    a = get('d',(6,))
    z = get('picks',y.shape,True)
    q = get('maps',t.shape)
    b = get('coeff',coef.shape)
    if f not in c['foci'] or lead not in c['leads'] or np.any((a<.1)|(a>2)) or np.any((z< -1)|(z>2)):
        raise ValueError('domain')
    j = 1+list(c['leads']).index(lead)
    pred,true = q.max(1)[1:],t.max(1)[1:]
    regret = true[j-1]-true.min()
    errors = []
    if f!=focus: errors.append('focus')
    if np.max(abs(b-coef))>1e-7: errors.append('coeff')
    if np.max(abs(q-maps(c,coef,a,f)))>1e-5: errors.append('propagation')
    if pred[j-1]-pred.min()>1e-5: errors.append('selection')
    if regret>.41: errors.append('regret')
    hits = int(np.sum((z==y)&(z>=0)))
    def relative(i):
        return 100*abs(q[i]-t[i]).sum()/t[i].sum()
    vals = [100*np.sqrt(np.mean(np.log(a/d)**2)),relative(0),relative(j),
            np.sqrt(np.mean((pred-true)**2)),100*(1-hits/max(1,int(np.sum(z>=0)))),
            100*(1-hits/int(np.sum(y>=0)))]
    if not np.isfinite(vals).all(): raise ValueError('overflow')
    errors.extend(k for k,v,cap in zip(AXES,vals,MAX) if v>cap)
    return errors,vals,regret


def execute():
    # Exclude caches, stale bytecode and symlinks to evaluator files.
    shutil.copytree('/workspace','source',symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git'))
    for path in [Path('source'),*Path('source').rglob('*')]:
        if path.is_symlink():
            if not path.resolve().is_relative_to(Path('source').resolve()):
                path.unlink()
        else:
            path.chmod(0o755 if path.is_dir() or path.stat().st_mode & 0o111 else 0o644)
    for name,digest in [('predict','184d3847c8860d9f9f7f34d2ce980893fb011b1b189cd3efb71bf89a086f9615'),
                        ('integral_transform','057f485aec5c954d65ccea86e72bd84da5fcfa6458370449378d73956985660a')]:
        head,marker,_ = Path('source',name+'.py').read_bytes().partition(b'# EDIT BELOW\n')
        prefix = head+marker
        if hashlib.sha256(prefix).hexdigest()!=digest: raise ValueError('prefix '+name)
    trusted = {}
    exec(prefix,trusted)
    subjects = []
    for i in np.random.default_rng(1847).permutation(24):
        family = list(REGIMES)[i//2]
        c,truth = heart(family,704610+int(i),trusted['project'])
        np.savez(f'in{len(subjects)}',**c)
        subjects.append((family,str(i),c,truth))
    start = time.monotonic()
    proc = subprocess.Popen([sys.executable,'-IB','worker.py'],start_new_session=True,
                            user=65534,group=65534,extra_groups=[],env=dict(os.environ,HOME=str(Path('output').resolve())))
    peak = 0
    issues = []
    try:
        while proc.poll() is None:
            mem = Path('/sys/fs/cgroup/memory.current')
            if mem.exists():
                used = int(mem.read_text())
                stat = dict(line.split() for line in mem.with_name('memory.stat').read_text().splitlines())
                used -= int(stat.get('inactive_file',0))
            else:
                used = sum(int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                           for pid in [os.getpid(),proc.pid] if Path(f'/proc/{pid}/statm').exists())
            peak = max(peak,used)
            if peak>=3*1024**3: issues.append('memory')
            if time.monotonic()-start>540: issues.append('timeout')
            if issues: break
            time.sleep(.08)
    finally:
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        proc.wait()
    if proc.returncode: issues.append('worker exit '+str(proc.returncode))
    record('execution','system',issues,seconds=time.monotonic()-start,peak_bytes=peak)
    scores = []
    for num,(family,i,c,truth) in enumerate(subjects):
        try:
            path = Path(f'output/out{num}.npz')
            if path.is_symlink() or not path.is_file() or path.stat().st_size>5000000:
                raise ValueError('missing or invalid result')
            with np.load(path,allow_pickle=False) as out:
                errors,v,regret = grade(c,truth,out)
            record(i,family,errors,metrics=dict(zip(AXES,v)),regret=regret)
            scores.append(v)
        except Exception as ex:
            record(i,family,[str(ex)[:120]])
    if len(scores)==24:
        means = np.mean(scores,axis=0)
        record('mean','pooled',[k for k,x,y in zip(AXES,means,POOL) if x>y],metrics=dict(zip(AXES,means)))
    else:
        record('mean','pooled',['missing subjects'])


try:
    execute()
except Exception as ex:
    record('execution','system',[str(ex)[:160]])
if len(cases)==1:
    for i in range(24):
        record(str(i),list(REGIMES)[i//2],['execution blocked'])
    record('mean','pooled',['missing subjects'])
passed = sum(c['passed'] for c in cases)
counts = {'total':len(cases),'pass':passed,'fail':len(cases)-passed}
(LOG/'results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases),allow_nan=False,indent=2))
(LOG/'reward.txt').write_text('1.0\n' if passed==26 else '0.0\n')
print(counts)

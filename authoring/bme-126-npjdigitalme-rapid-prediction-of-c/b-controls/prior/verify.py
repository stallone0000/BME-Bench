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
from phantom import heart, Simulator, REGIMES, COUNT

AXES = ['conduction','recovery','timing','deflections']
COMPONENTS = ['material','gain','clock','skew','deflections','train','rapid']
POOL = [.98,.132,.48,3.40]
MAX = [2.40,.245,.61,4.9]
N = COUNT * len(REGIMES)
LOG = Path('/logs/verifier')
cases = []
families = {}


def record(name,family,errors,**detail):
    cases.append(dict(name=name,family=family,passed=not errors,errors=errors,**detail))
    count = families.setdefault(family,dict(total=0,passed=0))
    count['total'] += 1
    count['passed'] += int(not errors)


def grade(c,truth,out):
    focus,d,y,coef,gain,offset,skew,response,(rest,fields,scores) = truth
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
    m = len(c['leads'])
    q = get('maps',(1+m,len(rest)))
    g = get('recovery',(6,))
    clock = get('offset',offset.shape)
    skew_pred = get('skew',(6,8))
    if np.max(abs(skew_pred.sum(1)))>1e-7: raise ValueError('reference')
    modes = get('program',(m,),True)
    if np.any((g<0)|(g>.8)) or np.any((modes<0)|(modes>=scores.shape[1])):
        raise ValueError('program or gain')
    modes = modes.astype(int)
    b = get('coeff',coef.shape)
    if f not in c['foci'] or lead not in c['leads'] or np.any((a<.1)|(a>2)) or np.any((z< -1)|(z>2)):
        raise ValueError('domain')
    j = list(c['leads']).index(lead)
    ids = np.arange(m),modes
    if not np.isfinite(scores[ids]).all():
        raise ValueError('energy')
    regret = scores[j,modes[j]]-scores.min()
    simulation = Simulator(c,coef,a,g)
    base,dynamic,risk = simulation.plan(f)
    errors = []
    if f!=focus: errors.append('focus')
    if np.max(abs(b-coef))>1e-7: errors.append('coeff')
    if np.max(abs(q-np.vstack([base,dynamic[ids]])))>1e-5: errors.append('propagation')
    if np.any(risk[ids]-risk.min(1)>1e-5): errors.append('program')
    if risk[j,modes[j]]-risk.min()>1e-5: errors.append('lead')
    if regret>.45: errors.append('regret')
    target = np.vstack([rest,fields[ids]])
    vals = [100*np.sqrt(np.mean(np.log(a/d)**2)),100*np.sqrt(np.mean((g-gain)**2)),
            np.sqrt(np.mean((clock-offset)**2)),np.sqrt(np.mean((skew_pred-skew)**2)),100*np.mean(z!=y),
            100*np.abs(q-target).sum()/target.sum(),
            np.sqrt(np.mean((simulation.calibrate()-response)**2))]
    if not np.isfinite(vals).all(): raise ValueError('overflow')
    axes = [max(vals[0],6*vals[5]),max(vals[6],.05*vals[1]),max(vals[2],2*vals[3]),vals[4]]
    errors.extend(k for k,x,y in zip(AXES,axes,MAX) if x>y)
    return errors,axes,regret,dict(zip(COMPONENTS,vals))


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
    for i in np.random.default_rng(1847).permutation(N):
        family = list(REGIMES)[i//COUNT]
        c,truth = heart(family,176150+int(i),trusted['project'])
        np.savez(f'in{len(subjects)}',**c)
        subjects.append((family,str(i),c,truth))
    start = time.monotonic()
    proc = subprocess.Popen([sys.executable,'-IB','worker.py',str(N)],start_new_session=True,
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
    scores = {k:[] for k in REGIMES}
    for num,(family,i,c,truth) in enumerate(subjects):
        try:
            path = Path(f'output/out{num}.npz')
            if path.is_symlink() or not path.is_file() or path.stat().st_size>5000000:
                raise ValueError('missing or invalid result')
            with np.load(path,allow_pickle=False) as out:
                errors,v,regret,parts = grade(c,truth,out)
            record(i,family,errors,metrics=dict(zip(AXES,v)),regret=regret,components=parts)
            scores[family].append(v)
        except Exception as ex:
            record(i,family,[str(ex)[:120]])
    def check(name,family,values,caps):
        if values is None:
            record(name,family,['missing subjects'])
        else:
            record(name,family,[k for k,x,y in zip(AXES,values,caps) if x>y],
                   metrics=dict(zip(AXES,values)))
    for family,rows in scores.items():
        worst = np.max(rows,axis=0) if len(rows)==COUNT else None
        check('worst',family,worst,MAX)
    rows = [v for group in scores.values() for v in group]
    if len(rows)==N:
        gain = np.mean([r['components']['gain'] for r in cases if 'components' in r])
        values = np.mean(rows,axis=0)
        errors = [k for k,x,y in zip(AXES,values,POOL) if x>y]
        if gain>1.43: errors.append('gain')
        record('mean','pooled',errors,metrics=dict(zip(AXES,values)),gain=gain)
    else:
        record('mean','pooled',['missing subjects'])


try:
    execute()
except Exception as ex:
    record('execution','system',[str(ex)[:160]])
if len(cases)==1:
    for i in range(N):
        record(str(i),list(REGIMES)[i//COUNT],['execution blocked'])
    for family in REGIMES: record('worst',family,['missing subjects'])
    record('mean','pooled',['missing subjects'])
passed = sum(c['passed'] for c in cases)
counts = {'total':len(cases),'pass':passed,'fail':len(cases)-passed}
(LOG/'results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases),allow_nan=False,indent=2))
(LOG/'reward.txt').write_text('1.0\n' if passed==N+len(REGIMES)+2 else '0.0\n')
print(counts)

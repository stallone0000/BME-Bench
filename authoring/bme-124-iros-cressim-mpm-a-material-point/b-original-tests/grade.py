import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

START = time.monotonic()
ROOT = Path(sys.argv[1])
BUILD = ROOT/'build'
JAIL = ROOT/'run'
LOG = Path('/logs/verifier')
MIB = 1024**2
LOW = [1]*4+[.10]*2+[1.18]*2+[.025]*2
HIGH = [4]*4+[.72]*2+[1.98]*2+[.36]*2
MID = [(a+b)/2 for a,b in zip(LOW,HIGH)]
AXES = ['tissue','interface','linear','moment','marker','deformation']
SINGLE = [.0256,.00575,.00270,.00378,.00685,.01375]
POOL = [.01405,.00205,.000955,.00121,.00271,.00720]
DRIVES = ['counterphase','pulse','rotation','thread_gap','chirp','needle_gap']
cases = []


def require(ok, message):
    if not ok:
        raise ValueError(message)


def record(family, name, passed, **details):
    cases.append(dict(family=family,name=name,**{'pass':bool(passed)},**details))


def limits(run):
    def limit(key, n):
        resource.setrlimit(key,(n,n))
    limit(resource.RLIMIT_CORE,0)
    limit(resource.RLIMIT_AS,(768 if run else 2800)*MIB)
    limit(resource.RLIMIT_FSIZE,(2 if run else 128)*MIB)
    if run:
        os.chroot(JAIL)
        os.chdir('/')
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    if run:
        limit(resource.RLIMIT_NPROC,1)


def execute(cmd, data=None):
    run = data is not None
    timeout = min(30 if run else 160,570-(time.monotonic()-START))
    require(timeout>0,'verification budget')
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=out,stderr=err,
                           env={'PATH':'/usr/bin:/bin','LC_ALL':'C'},
                           cwd=BUILD, start_new_session=True,
                           preexec_fn=lambda: limits(run))
        try:
            p.communicate(data,timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()
            raise ValueError('timeout')
        if p.returncode:
            if not run:
                err.seek(0)
                print(err.read(2000))
            raise ValueError('contact residual' if p.returncode==42 else f'exit {p.returncode}')
        out.seek(0)
        return out.read(2*MIB+1)


def build():
    ROOT.chmod(0o711)
    BUILD.mkdir()
    JAIL.mkdir()
    src=Path('/workspace')
    fixed=dict(line.split()[::-1] for line in Path('fixed.sha256').read_text().splitlines())
    edits=['identify.cpp','core/constitutive_models.h','core/mpm_rigid_contact.h']
    for name in [*fixed,*edits]:
        f=src/name
        require(stat.S_ISREG(f.lstat().st_mode) and f.resolve()==f and f.stat().st_size<=256*1024,name)
        data=f.read_bytes()
        if name in fixed:
            require(hashlib.sha256(data).hexdigest()==fixed[name],name)
        dest=BUILD/name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(data)
    shutil.copyfile('observer.cpp',BUILD/'observer.cpp')
    BUILD.chmod(0o755)
    os.chown(BUILD,65534,65534)
    execute(['/bin/sh','build.sh'])
    shutil.copyfile(BUILD/'bench',JAIL/'bench')
    (JAIL/'bench').chmod(0o555)


def invoke(text, size, fit=False):
    raw=execute(['/bench']+(['fit'] if fit else []),text.encode())
    require(len(raw)<=2*MIB and len(raw.split())==size,'shape')
    v=list(map(float,raw.split()))
    require(all(map(math.isfinite,v)),'nonfinite')
    if fit:
        require(all(a<=x<=b for a,x,b in zip(LOW,v,HIGH)),'parameter bounds')
    else:
        require(.65<=v[0]<=1<=v[1]<=1.45,'volume bounds')
    return v


def rms(xs):
    return math.sqrt(math.fsum(x*x for x in xs)/len(xs))


def errors(d,p,y):
    z=d['target']
    e=[(x-t)/(b-a) for x,t,a,b in zip(p,d['p'],LOW,HIGH)]
    end=2+84*int(d['replay'].split()[2])
    def relative(indices,identity=False):
        idx=list(indices)
        return rms([y[k]-z[k] for k in idx])/rms([z[k]-(identity and (k-end)%12 in (3,7,11)) for k in idx])
    def rows(cols):
        return relative(k+c for k in range(2,end,84) for c in cols)
    return [rms(e[:6]),rms(e[6:]),rows([0,1,2,6,7,8]),rows([3,4,5,9,10,11]),
            rows(range(12,84)),relative((k for k in range(end,len(z)) if (k-end)%12>=3),True)]


def evaluate():
    build_error=None
    try:
        build()
    except Exception as exc:
        build_error=str(exc)
    record('integrity','build',build_error is None,error=build_error)
    scores=[]
    for i in range(12):
        d=json.loads(Path(f'{i}.json').read_text())
        def replay(p):
            return invoke(d['replay']+' '.join(map(str,p))+'\n',len(d['target']))
        drive=DRIVES[i%6]
        issue=build_error
        try:
            require(issue is None,issue)
            y=replay(MID)
            ratio=max(abs(a-b)/(.0003+.00002*abs(b)) for a,b in zip(y,d['nominal']))
            record(drive,i,ratio<=1,nominal_ratio=ratio)
        except Exception as exc:
            issue=str(exc)
            record(drive,i,False,error=issue)
        row=None
        before=time.monotonic()
        try:
            require(issue is None,issue)
            p=invoke(d['fit'],10,True)
            y=replay(p)
            row=errors(d,p,y)
            scores.append(row)
            record('fit_replay',i,True,estimate=p,J=y[:2],seconds=time.monotonic()-before)
        except Exception as exc:
            record('fit_replay',i,False,error=str(exc))
        for j,axis in enumerate(AXES):
            record(axis,i,row is not None and row[j]<=SINGLE[j],value=None if row is None else row[j],limit=SINGLE[j])
    for j,axis in enumerate(AXES):
        v=math.fsum(r[j] for r in scores)/12 if len(scores)==12 else None
        record('pooled',axis,v is not None and v<=POOL[j],value=v,limit=POOL[j])


def counts(items):
    n=len(items)
    p=sum(c['pass'] for c in items)
    return {'total':n,'pass':p,'fail':n-p}


evaluate()
groups={f:counts([c for c in cases if c['family']==f]) for f in sorted({c['family'] for c in cases})}
result=dict(counts=counts(cases),families=groups,cases=cases,seconds=time.monotonic()-START)
(LOG/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(result['counts'],groups,result['seconds'])
if len(cases)==103 and all(c['pass'] for c in cases):
    (LOG/'reward.txt').write_text('1.0\n')

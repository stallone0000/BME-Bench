import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time

START = time.monotonic()
TEST = Path('/tests')
WORK = Path('/workspace')
ROOT = Path(sys.argv[1])
SRC = ROOT/'src'
JAIL = ROOT/'run'
MB = 1024**2
LOW = [1]*4+[.1]*2+[1.18]*2+[.025]*2
HIGH = [4]*4+[.72]*2+[1.98]*2+[.36]*2
MID = [(a+b)/2 for a,b in zip(LOW,HIGH)]
AXES = 'tissue interface linear moment marker deformation'.split()
LIMIT = {
 0: [.0173,.00433,.00113,.00123,.0055,.0088],
 36:[.0141,.0035,.00070,.00095,.0041,.0074],
 44:[.0156,.00387,.00148,.00141,.00417,.00655],
 53:[.017,.00427,.00117,.00126,.00460,.00685],
 62:[.0186,.00462,.00115,.00166,.00647,.00930],
 71:[.020,.00499,.00218,.00194,.00850,.015],
 80:[.0216,.00536,.00140,.00142,.00975,.0155],
}
cases = []

def check(condition, message):
    if not condition:
        raise ValueError(message)

def execute(build, data=b''):
    # Static runtime sees only its binary. No syscall filters.
    def isolate():
        os.setsid()
        if not build:
            os.chroot(JAIL)
            os.chdir('/')
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
        for what,limit in [(resource.RLIMIT_AS,(3072 if build else 768)*MB),
                           (resource.RLIMIT_FSIZE,(256 if build else 2)*MB),
                           (resource.RLIMIT_CORE,0)]:
            resource.setrlimit(what,(limit,limit))
    fit = isinstance(data,str)
    cmd = ['/bin/sh','build.sh'] if build else ['/bench']+(['fit'] if fit else [])
    budget = min(160 if build else 30, START+575-time.monotonic())
    check(budget>0,'grader deadline')
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p = subprocess.Popen(cmd, cwd=SRC if build else JAIL, env={'PATH':'/usr/bin:/bin','LC_ALL':'C'},
                             stdin=subprocess.PIPE, stdout=out, stderr=err, preexec_fn=isolate)
        try:
            p.communicate(data.encode() if fit else data,timeout=budget)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()
            raise ValueError('timeout')
        err.seek(0)
        check(p.returncode==0,'exit %d '%p.returncode+err.read(240).decode(errors='replace'))
        if build:
            return
        out.seek(0)
        return out.read(2*MB+1)

def build():
    ROOT.chmod(0o711)
    SRC.mkdir()
    JAIL.mkdir()
    (SRC/'core').mkdir()
    check(not (WORK/'core').is_symlink(),'core symlink')
    entries = {name:digest for digest,name in (s.split() for s in (TEST/'fixed.sha256').read_text().splitlines())}
    for name in ('identify.cpp','core/constitutive_models.h','core/mpm_rigid_contact.h'):
        entries[name] = None
    for name,digest in entries.items():
        path=WORK/name
        check(not path.is_symlink() and path.is_file() and path.stat().st_size<=256*1024,name)
        buf=path.read_bytes()
        check(not digest or hashlib.sha256(buf).hexdigest()==digest,'modified '+name)
        (SRC/name).write_bytes(buf)
    shutil.copyfile(TEST/'observer.cpp',SRC/'observer.cpp')
    driver=SRC/'driver.cpp'
    driver.write_text(driver.read_text().replace('using namespace tissue;',
        'namespace tissue {void verifySteps(unsigned);}\nusing namespace tissue;').replace(
        'auto out=simulate(a,p);','auto out=simulate(a,p); verifySteps(a.frames.size());'))
    os.chown(SRC,65534,65534)
    execute(True)
    binary=SRC/'bench'
    check(binary.is_file() and not binary.is_symlink(),'binary')
    shutil.copyfile(binary,JAIL/'bench')
    (JAIL/'bench').chmod(0o555)

def parse(buf,n):
    tokens=buf.split()
    check(len(tokens)==n,'wrong output length')
    xs=list(map(float,tokens))
    check(all(map(math.isfinite,xs)),'nonfinite output')
    return xs

def fit(d):
    n=len(d['phase'])
    x=parse(execute(False,d['fit']),10+2*n)
    check(all(a<=z<=b for a,b,z in zip(LOW,HIGH,x)),'parameter range')
    check(all(.02<=z<=.48 for z in x[10:10+n]),'phase range')
    check(all(z in (0,1) for z in x[10+n:]),'bank')
    return x[:10],x[10:10+n],x[10+n:]

def replay(d,p,n):
    buf=(d['replay']+' '+' '.join(map(str,p))+'\n').encode()
    x=parse(execute(False,buf),2+87*n+512*12)
    check(.65<=x[0]<=1<=x[1]<=1.45,'volume range')
    return x

def midpoint(d,n):
    x=replay(d,MID,n)
    ratio=max(abs(a-b)/(.0003+.00002*abs(b)) for a,b in zip(x,d['mid']))
    check(ratio<=1,'midpoint ratio %.9g'%ratio)
    return ratio

def fields(x,n,phase,bank):
    linear,moment,marker,F=[],[],[],[]
    prev=[0.]*12
    for k in range(n):
        i=2+84*k
        f=phase[k%len(phase)]
        rho=.47 if bank[k%len(bank)] else .12
        for j,y in enumerate(x[i:i+12]):
            z=(1-rho)*y+rho*prev[j]
            (moment if j%6>=3 else linear).extend((y,(1-f)*z+f*prev[j]))
            prev[j]=z
        marker.extend(x[i+12:i+84])
    for i in range(2+87*n,len(x),12):
        F.extend(x[i+3+j]-(j%4==0) for j in range(9))
    return linear,moment,marker,F

def errors(d,n,est,x):
    p,phase,bank=est
    sq=[((z-y)/(b-a))**2 for z,y,a,b in zip(p,d['target'],LOW,HIGH)]
    scores=[math.sqrt(sum(sq[:6])/6),math.sqrt(sum(sq[6:])/4)]
    for u,v in zip(fields(x,n,phase,bank),fields(d['truth'],n,d['phase'],d['bank'])):
        scores.append(math.sqrt(math.fsum((a-b)**2 for a,b in zip(u,v))/math.fsum(b*b for b in v)))
    return scores

def attempt(group,name,fn,*args):
    start=time.monotonic()
    case=dict(family=group,name=name)
    cases.append(case)
    try:
        result=fn(*args)
        case['pass']=True
        if fn==midpoint:
            case['max_ratio']=result
        return result if result is not None else True
    except Exception as exc:
        case.update({'pass':False,'reason':str(exc)[:320]})
    finally:
        case['sec']=round(time.monotonic()-start,3)

def gate(group,name,score,limit):
    cases.append({'family':group,'name':name,'value':score,'limit':limit,
                  'pass':score is not None and score<=limit})

def run():
    ready=attempt('host','build',build)
    rows=[]
    for i in range(12):
        d=json.loads((TEST/f'{i}.json').read_bytes())
        n=int(d['replay'].split()[2])
        group=f'replay-{n}'
        name=f'specimen-{i}/'
        def blocked():
            raise ValueError('prerequisite failed')
        if ready:
            attempt(group,name+'midpoint',midpoint,d,n)
            est=attempt(group,name+'fit',fit,d)
        else:
            attempt(group,name+'midpoint',blocked)
            est=attempt(group,name+'fit',blocked)
        x=attempt(group,name+'physics',replay,d,est[0],n) if est else attempt(group,name+'physics',blocked)
        row=errors(d,n,est,x) if x else [None]*6
        rows.append(row)
        for axis,val,lim in zip(AXES,row,LIMIT[n]):
            gate(group,name+axis,val,lim)
    for axis,col,lim in zip(AXES,zip(*rows),LIMIT[0]):
        gate('pooled',axis,None if None in col else math.fsum(col)/12,lim)

def counts(items):
    p=sum(c['pass'] for c in items)
    return {'total':len(items),'pass':p,'fail':len(items)-p}

try:
    run()
except Exception as exc:
    cases.append({'family':'internal','name':'grader','pass':False,'reason':str(exc)})
families={k:counts([c for c in cases if c['family']==k]) for k in sorted({c['family'] for c in cases})}
report=dict(counts=counts(cases),families=families,cases=cases,sec=time.monotonic()-START)
Path('results.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
if len(cases)==115 and not report['counts']['fail']:
    Path('reward.txt').write_text('1.0\n')
print(report['counts'])

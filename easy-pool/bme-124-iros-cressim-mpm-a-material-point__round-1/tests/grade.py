import hashlib, json, math, os, resource, shutil, subprocess, sys, tempfile, time
from pathlib import Path

END=time.monotonic()+575
TEST=Path('/tests')
WORK=Path(sys.argv[1])
SRC=Path('/workspace')
LOW=[1]*4+[.1]*2+[1.18]*2+[.025]*2
HIGH=[4]*4+[.72]*2+[1.98]*2+[.36]*2
MID=[(a+b)/2 for a,b in zip(LOW,HIGH)]
AXES='tissue interface linear moment marker deformation'.split()
LIMIT={
 0:[.0173,.00433,.00113,.00123,.0055,.0088],
 36:[.0141,.00350,.00070,.00095,.00410,.00740],
 44:[.0156,.00387,.00148,.00141,.00417,.00655],
 53:[.0170,.00427,.00117,.00126,.00460,.00685],
 62:[.0186,.00462,.00115,.00166,.00647,.00930],
 71:[.0200,.00499,.00218,.00194,.00850,.0150],
 80:[.0216,.00536,.00140,.00142,.00975,.0155]}
cases=[]

def require(ok,reason):
    if not ok:
        raise ValueError(reason)

def run(args, data='', build=False):
    def isolate():
        for k,v in [(resource.RLIMIT_CORE,0),(resource.RLIMIT_AS,(3072 if build else 768)<<20),
                    (resource.RLIMIT_FSIZE,(256 if build else 2)<<20)]:
            resource.setrlimit(k,(v,v))
        if not build:
            os.chroot('.')
            os.chdir('/')
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
        if not build:
            resource.setrlimit(resource.RLIMIT_NPROC,(1,1))
    seconds=min(160 if build else 30,END-time.monotonic())
    require(seconds>0,'deadline')
    with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
        r=subprocess.run(args,cwd=WORK/('src' if build else 'empty'),input=data.encode(),
            stdout=out,stderr=err,timeout=seconds,preexec_fn=isolate,env={'PATH':'/usr/bin:/bin','LC_ALL':'C'})
        require(r.returncode==0,'exit '+str(r.returncode))
        if build:
            return
        require(max(out.tell(),err.tell())<=2<<20,'output size')
        out.seek(0)
        values=list(map(float,out.read().split()))
        require(all(map(math.isfinite,values)),'nonfinite')
        return values

def compile_source():
    fixed={Path(p):h for h,p in (l.split() for l in (TEST/'fixed.sha256').read_text().splitlines())}
    dest=WORK/'src'
    (dest/'core').mkdir(parents=True)
    require(not SRC.is_symlink() and not (SRC/'core').is_symlink(),'source path')
    for p in [*fixed,Path('identify.cpp'),Path('core/constitutive_models.h'),Path('core/mpm_rigid_contact.h')]:
        f=SRC/p
        require(f.is_file() and not f.is_symlink() and f.stat().st_size<=262144,str(p))
        data=f.read_bytes()
        if p in fixed:
            require(hashlib.sha256(data).hexdigest()==fixed[p],str(p))
        (dest/p).write_bytes(data)
    shutil.copyfile(TEST/'observer.cpp',dest/'observer.cpp')
    WORK.chmod(0o711)
    os.chown(dest,65534,65534)
    run(['/bin/sh','build.sh'],build=True)
    (WORK/'empty').mkdir()
    shutil.copyfile(dest/'bench',WORK/'empty/bench')
    (WORK/'empty/bench').chmod(0o111)

def replay(d,n,p):
    a=run(['/bench'],d['replay']+' '+' '.join(map(str,p))+'\n')
    require(len(a)==2+87*n+512*12,'trace size')
    require(.65<=a[0]<=1<=a[1]<=1.45,'determinant')
    return a

def fields(a,n,phase,bank):
    z=[0.]*12
    linear,moment,marker=[],[],[]
    for k in range(n):
        row=a[2+84*k:2+84*(k+1)]
        marker.extend(row[12:])
        i=k%len(phase)
        rho=(.12,.47)[bank[i]]
        for j,y in enumerate(row[:12]):
            prev=z[j]
            z[j]=(1-rho)*y+rho*prev
            (linear if j%6<3 else moment).extend((y,(1-phase[i])*z[j]+phase[i]*prev))
    F=[v-int(i%12 in (3,7,11)) for i,v in enumerate(a[-6144:]) if i%12>=3]
    return linear,moment,marker,F

def scores(d,n):
    t=len(d['phase'])
    x=run(['/bench','fit'],d['fit']+'\n')
    require(len(x)==10+2*t,'fit shape')
    p,f,b=x[:10],x[10:10+t],x[10+t:]
    require(all(l<=v<=h for l,v,h in zip(LOW,p,HIGH)),'parameters')
    require(all(.02<=v<=.48 for v in f) and all(v in (0,1) for v in b),'schedule')
    errors=[(v-u)/(h-l) for v,u,l,h in zip(p,d['target'],LOW,HIGH)]
    pred=fields(replay(d,n,p),n,f,list(map(int,b)))
    truth=fields(d['truth'],n,d['phase'],d['bank'])
    return [math.hypot(*errors[:6])/math.sqrt(6),math.hypot(*errors[6:])/2]+[
        math.dist(a,z)/math.hypot(*z) for a,z in zip(pred,truth)]

def record(family,name,ok,**info):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},**info))

def gates(n,name,row):
    for axis,val,cap in zip(AXES,row,LIMIT[n]):
        record(str(n) if n else 'pooled',name+'/'+axis,val is not None and val<=cap,value=val,limit=cap)

def main():
    compile_source()
    record('build','integrity and compile',True)
    rows=[]
    for i in range(12):
        d=json.loads((TEST/f'{i}.json').read_text())
        n=int(d['replay'].split()[2])
        key=f'specimen-{i}'
        try:
            a=replay(d,n,MID)
            ratio=max(abs(x-y)/(.0003+.00002*abs(y)) for x,y in zip(a,d['mid']))
            record(str(n),key+'/midpoint',ratio<=1,value=ratio,limit=1)
        except Exception as e:
            record(str(n),key+'/midpoint',False,error=str(e)[:120])
        try:
            row=scores(d,n)
            require(all(map(math.isfinite,row)),'nonfinite metric')
            record(str(n),key+'/fit-replay',True)
        except Exception as e:
            record(str(n),key+'/fit-replay',False,error=str(e)[:120])
            row=[None]*6
        rows.append(row)
        gates(n,key,row)
    gates(0,'mean',[math.fsum(col)/12 if None not in col else None for col in zip(*rows)])

try:
    main()
except Exception as e:
    record('build','verification',False,error=str(e)[:120])

def counts(group):
    p=sum(c['pass'] for c in group)
    return {'total':len(group),'pass':p,'fail':len(group)-p}

families={k:counts([c for c in cases if c['family']==k]) for k in sorted({c['family'] for c in cases})}
Path('results.json').write_text(json.dumps(dict(counts=counts(cases),families=families,cases=cases),allow_nan=False))
if len(cases)==103 and all(c['pass'] for c in cases):
    Path('reward.txt').write_text('1.0\n')

import json, os, resource, shutil, subprocess, sys, time, math
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from generate import names,generate
from contextlib import redirect_stdout

cases=[]
metrics=[]
axes='JMAU'
bounds={'pooled':[.170,.0445,11.5,12.5], 'worst':[.186,.0535,13.2,14.8]}

def record(name,ok,**kw):
    cases.append(dict(name=name,**{'pass':ok},**kw))
    print(cases[-1],flush=True)

def isolate():
    os.chroot('jail')
    os.chdir('/')
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    resource.setrlimit(resource.RLIMIT_FSIZE,(2**25,2**25))

def main():
    Path('submission').mkdir()
    for src in (root/'sources').iterdir():
        shutil.copyfile(src,src.name)
        user=Path('/workspace')/src.name
        if user.is_symlink() or not user.is_file() or user.stat().st_size>1048576:
            raise ValueError(src.name)
        data=user.read_bytes()
        if src.name in ('seed.cpp','pe.cpp'):
            marker=b'// EXTENSION POINT\n'
            if not data.startswith(src.read_bytes().split(marker)[0]+marker):
                raise ValueError(src.name)
            (Path('submission')/src.name).write_bytes(data)
        elif data!=src.read_bytes():
            raise ValueError(src.name)
    shutil.copyfile(root/'audit.cpp','audit.cpp')
    subprocess.run(['bash',root/'build.sh'],check=True,timeout=150,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    Path('jail').mkdir(mode=0o755)
    shutil.move('mapper','jail/mapper')
    record('build',True)
    for i in range(12):
        with open(str(i),'w') as f,redirect_stdout(f):
            generate(i)
    start=time.monotonic()
    def remaining():
        return max(.01,360-(time.monotonic()-start))
    for i,name in enumerate(names):
        try:
            with open(str(i)) as inp,open('output','wb') as out:
                subprocess.run(['/mapper'],stdin=inp,stdout=out,stderr=subprocess.DEVNULL,
                               preexec_fn=isolate,env={},check=True,timeout=remaining())
            with open(str(i)) as inp:
                r=subprocess.run(['./audit','output'],stdin=inp,capture_output=True,check=True,timeout=remaining())
            j,m,a,u=map(float,r.stdout.split())
            v=[j,m,a/960,u/960]
            if not all(map(math.isfinite,v)): raise ValueError()
            metrics.append(v)
            record(name,all(x<=b+1e-10 for x,b in zip(v,bounds['worst'])),values=v)
        except Exception as err:
            record(name,False,error=str(err),details=getattr(err,'stderr',b'').decode() if getattr(err,'stderr',None) else '')
    for family,limits in bounds.items():
        for idx,axis in enumerate(axes):
            v=[row[idx] for row in metrics]
            x=(math.fsum(v)/12 if family=='pooled' else max(v)) if len(v)==12 else None
            record(family+'_'+axis,x is not None and x<=limits[idx]+1e-10,value=x,limit=limits[idx])
try:
    main()
except Exception as err:
    record('setup',False,error=str(err))
p=sum(c['pass'] for c in cases)
n=len(cases)
log=Path('/logs/verifier')
(log/'results.json').write_text(json.dumps({'counts':{'total':n,'pass':p,'fail':n-p},
    'families':{c['name']:c['pass'] for c in cases},'cases':cases},indent=2))
(log/'reward.txt').write_text('1.0\n' if p==n==21 else '0.0\n')

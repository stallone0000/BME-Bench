import os, sys, resource, subprocess as sp, time, json, shutil, math
from pathlib import Path
from panels import names, generate

root=Path('/tests')
logs=Path('/logs/verifier')
axes='JMAUTV'
limits={'pooled':[.171,.0496,19,14.5,.00157,.0598], 'worst':[.365,.102,21.5,19.4,.00224,.108]}
cases=[]
metrics={}
def record(name,ok,**info):
    cases.append(dict(name=name,**{'pass':ok},**info))

def restrict():
    resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2)
    resource.setrlimit(resource.RLIMIT_FSIZE,(32<<20,)*2)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.chroot('jail')
    os.chdir('/')
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

def prepare():
    for f in (root/'fixed').iterdir():
        src=Path('/workspace')/f.name
        bound=1048576 if f.name in ('seed.cpp','pe.cpp') else f.stat().st_size
        if src.is_symlink() or not src.is_file() or src.stat().st_size>bound:
            raise ValueError(f.name)
        buf=src.read_bytes()
        if f.name in ('seed.cpp','pe.cpp'):
            if not buf.startswith(f.read_bytes()):
                raise ValueError('prefix '+f.name)
            shutil.copyfile(f,'clean_'+f.stem+'.cc')
        elif buf!=f.read_bytes():
            raise ValueError('immutable '+f.name)
        Path(f.name).write_bytes(buf)
    for name in ['audit.cpp','guard.cpp']:
        shutil.copyfile(root/name,name)
    sp.run(['bash',root/'build.sh'],check=True,timeout=150,stdout=sp.DEVNULL,stderr=sp.DEVNULL)
    Path('jail').mkdir(mode=0o755)
    shutil.move('mapper','jail/mapper')
    Path('jail/mapper').chmod(0o755)

def grade():
    prepare()
    record('build',True)
    for i in range(12):
        with open(str(i),'w') as f:
            generate(i,f)
    deadline=time.monotonic()+360
    def remaining():
        return max(.001,deadline-time.monotonic())
    rows=[]
    for i,name in enumerate(names):
        try:
            with open(str(i)) as inp,open('out','wb') as out:
                sp.run(['/mapper'],stdin=inp,stdout=out,stderr=sp.DEVNULL,check=True,
                       preexec_fn=restrict,env={'LC_ALL':'C'},timeout=remaining())
            with open(str(i)) as inp:
                res=sp.run(['./audit','out'],stdin=inp,capture_output=True,timeout=remaining())
            if res.returncode:
                raise ValueError(res.stderr[:100].decode(errors='replace'))
            row=list(map(float,res.stdout.split()))
            if len(row)!=len(axes) or not all(map(math.isfinite,row)):
                raise ValueError('metrics')
            rows.append(row)
            metrics[name]=dict(zip(axes,row))
            record(name,True,metrics=metrics[name])
        except Exception as e:
            record(name,False,error=str(e)[:200])
            if remaining()<.01:
                break
    if len(rows)==12:
        for kind,op in [('pooled',lambda x:math.fsum(x)/12),('worst',max)]:
            for axis,col,cap in zip(axes,zip(*rows),limits[kind]):
                value=op(col)
                record(kind+'_'+axis,value<=cap+1e-10,value=value,limit=cap)

try:
    grade()
except Exception as e:
    record('build' if not cases else 'error',False,error=str(e)[:200])
for name in names+[k+'_'+a for k in limits for a in axes]:
    if not any(c['name']==name for c in cases):
        record(name,False,error='not evaluated')
p=sum(c['pass'] for c in cases)
n=len(cases)
families={c['name']:c['pass'] for c in cases}
(logs/'results.json').write_text(json.dumps(dict(counts={'total':n,'pass':p,'fail':n-p},
    families=families,cases=cases),indent=2,allow_nan=False))
(logs/'reward.txt').write_text('1.0\n' if n==p else '0.0\n')

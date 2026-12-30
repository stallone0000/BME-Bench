import json, os, resource, shutil, signal, stat, subprocess, sys, time
from pathlib import Path
sys.path.insert(0,'/tests')
from panels import generate, names

root=Path('/tests/fixed')
logs=Path('/logs/verifier')
cases=[]
scores={}
families={}
axes='JMAU'
def record(name, ok, **info):
    cases.append(dict(name=name, **{'pass':ok}, **info))
    families[name]=ok

def run(args, seconds, **kwargs):
    p=subprocess.Popen(args,start_new_session=True,**kwargs)
    try:
        if p.wait(timeout=max(.001,seconds)):
            raise ValueError(f'{args[0]} returned {p.returncode}')
    finally:
        try: os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError: pass

def limits():
    for r,v in [(resource.RLIMIT_AS,1<<30),(resource.RLIMIT_FSIZE,32<<20)]:
        resource.setrlimit(r,(v,v))
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

def build():
    dest=Path('submission')
    dest.mkdir()
    for f in root.iterdir():
        shutil.copy(f,f.name)
        src=Path('/workspace')/f.name
        if not stat.S_ISREG(src.lstat().st_mode) or src.stat().st_size>1048576:
            raise ValueError(f.name)
        data=src.read_bytes()
        if f.name in ('seed.cpp','pe.cpp'):
            marker=b'// EXTENSION POINT\n'
            if not data.startswith(f.read_bytes().split(marker)[0]+marker):
                raise ValueError(f.name+' prefix')
        elif data!=f.read_bytes():
            raise ValueError(f.name+' changed')
        (dest/f.name).write_bytes(data)
    os.chown(dest,65534,65534)
    run(['bash','/tests/build.sh'],150)
    shutil.rmtree(dest)
    Path('empty').mkdir()

def grade():
    build()
    record('build',True)
    deadline=time.monotonic()+360
    for i,name in enumerate(names):
        try:
            Path('error').write_text('')
            with open('input','w') as f: generate(i,f)
            os.chmod('input',0o600)
            with open('input') as f,open('output','wb') as out:
                run(['../mapper'],deadline-time.monotonic(),stdin=f,stdout=out,
                    cwd='empty',preexec_fn=limits,stderr=subprocess.DEVNULL,env={})
            with open('input') as f,open('values','w') as v,open('error','w') as e:
                run(['./check','output'],deadline-time.monotonic(),stdin=f,stdout=v,stderr=e)
            vals=list(map(float,Path('values').read_text().split()))
            scores[name]=vals
            record(name,all(x<=b+1e-10 for x,b in zip(vals,worst)),means=dict(zip(axes,vals)))
        except Exception as exc:
            record(name,False,error=str(exc),detail=Path('error').read_text()[:160] if Path('error').exists() else '')
            if time.monotonic()>deadline: break

worst=[.299,.157,10.85,8.95]
try: grade()
except Exception as exc: record('build',False,error=str(exc))
for n in names:
    if n not in families: record(n,False,error='unavailable')
for label,bounds,fn in [('pooled',[.240,.131,9.5,8.3],lambda col:sum(col)/12),('worst',worst,max)]:
    for i,b in enumerate(bounds):
        x=fn([s[i] for s in scores.values()]) if len(scores)==12 else None
        record(label+'_'+axes[i],x is not None and x<=b+1e-10,value=x,limit=b)
p=sum(families.values())
total=len(cases)
(logs/'results.json').write_text(json.dumps(dict(counts={'total':total,'pass':p,'fail':total-p},
    families=families,cases=cases),indent=2)+'\n')
(logs/'reward.txt').write_text('1.0\n' if p==total else '0.0\n')

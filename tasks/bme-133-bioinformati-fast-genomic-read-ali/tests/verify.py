import json, math, os, resource, shutil, signal, subprocess, sys, time
from pathlib import Path
from panels import generate, names

root = Path(__file__).resolve().parent
log = Path('/logs/verifier')
fixed = root/'fixed'
axes = 'JMAUTV'
bounds = {'pooled':[.171,.0496,19,14.5,.00157,.0598],
          'worst':[.365,.102,21.5,19.4,.00224,.108]}
cases = []
families = {}
def record(name, passed, **info):
    cases.append(dict(name=name, **{'pass':passed}, **info))
    families[name] = passed
    n = sum(c['pass'] for c in cases)
    (log/'results.json').write_text(json.dumps(dict(counts={'total':len(cases),'pass':n,
        'fail':len(cases)-n}, families=families, cases=cases), indent=2))

def build():
    for f in fixed.iterdir():
        src = Path('/workspace')/f.name
        if not src.is_file() or src.is_symlink() or src.stat().st_size>1048576:
            raise ValueError(f.name)
        data = src.read_bytes()
        ref = f.read_bytes()
        if f.name in ('seed.cpp','pe.cpp'):
            marker = b'// EXTENSION POINT\n'
            if not data.startswith(ref.split(marker)[0]+marker):
                raise ValueError(f.name)
            Path(f.name).write_bytes(data)
        elif data != ref:
            raise ValueError(f.name)
        else:
            shutil.copyfile(f,f.name)
    for f in ['guard.cpp','score.cpp']:
        shutil.copyfile(root/f,f)
    Path('jail').mkdir()
    deadline = time.monotonic()+150
    for cmd in ['gcc -O3 -c bwt.c kalloc.c',
                'g++ -O3 -std=c++17 -Dmb_pair=checked_pair -c driver.cpp',
                'g++ -O3 -std=c++17 -static driver.o guard.cpp seed.cpp pe.cpp bwt.o kalloc.o -o jail/mapper',
                'g++ -O3 -std=c++17 -DAUDIT -Ifixed score.cpp fixed/driver.cpp fixed/seed.cpp fixed/pe.cpp bwt.o kalloc.o -o score']:
        subprocess.run(cmd.split(),check=True,timeout=deadline-time.monotonic(),
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def isolate():
    for kind,limit in [(resource.RLIMIT_AS,1<<30),(resource.RLIMIT_FSIZE,32<<20),
                       (resource.RLIMIT_CORE,0)]:
        resource.setrlimit(kind,(limit,limit))
    os.chroot('jail')
    os.chdir('/')
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

def run(k,deadline):
    data = ('\n'.join(generate(k))+'\n').encode()
    with open('stream','wb') as f:
        p=subprocess.Popen(['/mapper'],stdin=subprocess.PIPE,stdout=f,stderr=subprocess.DEVNULL,
                           preexec_fn=isolate,start_new_session=True,env={})
        try:
            p.communicate(data,timeout=deadline-time.monotonic())
        finally:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
        if p.returncode: raise ValueError(f'exit {p.returncode}')
    result=subprocess.run(['./score','stream'],input=data,capture_output=True,
                          timeout=deadline-time.monotonic())
    if result.returncode: raise ValueError(result.stderr.decode()[:120])
    values=list(map(float,result.stdout.split()))
    if len(values)!=6 or not all(map(math.isfinite,values)): raise ValueError('scores')
    return values

try:
    shutil.copytree(fixed,'fixed')
    build()
except Exception as e:
    record('source/build',False,error=str(e))
    sys.exit()
record('source/build',True)
deadline=time.monotonic()+360
scores=[]
for k,name in enumerate(names):
    try:
        if time.monotonic()>=deadline: raise TimeoutError('regime deadline')
        values=run(k,deadline)
        scores.append(values)
        record(name,True,pairs=960,metrics=dict(zip(axes,values)))
    except Exception as e:
        record(name,False,error=str(e))
if len(scores)==12:
    for group,limits in bounds.items():
        for axis,limit,col in zip(axes,limits,zip(*scores)):
            value=max(col) if group=='worst' else math.fsum(col)/12
            record(group+'-'+axis,value<=limit+1e-10,value=value,limit=limit)
    if all(families.values()):
        (log/'reward.txt').write_text('1.0\n')

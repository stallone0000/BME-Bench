import sys,os,subprocess,pickle,struct,json,shutil,time
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
from courses import names,course
from score import measure,limits
root=Path(sys.argv[1])
logs=Path('/logs/verifier')
rows=[dict(id=i,family=names[i//2],errors=['incomplete'],metrics={}) for i in range(12)]
workers=[]
def save(done=False):
    families={}
    for name in names:
        group=[r for r in rows if r['family']==name]
        families[name]=dict(total=2,**{'pass':sum(not r['errors'] for r in group)})
        families[name]['fail']=2-families[name]['pass']
    pool={k:float(np.mean([r['metrics'][k] for r in rows])) for k in limits if all(k in r['metrics'] for r in rows)}
    failures=[k for k in limits if k not in pool or pool[k]>limits[k][0]]
    passed=sum(f['pass'] for f in families.values())
    data=dict(counts={'total':12,'pass':passed,'fail':12-passed},families=families,cases=rows,pooled=pool,pooled_failures=failures,complete=done)
    tmp=logs/'pending'
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2))
    tmp.replace(logs/'results.json')
    if done and passed==12 and not failures: (logs/'reward.txt').write_text('1.0\n')

def launch(uid):
    home=root/str(uid)
    home.mkdir(mode=0o700)
    os.chown(home,uid,uid)
    p=subprocess.Popen([sys.executable,'-IB',str(root/'worker.py')],cwd=root/'src',
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
        user=uid,group=uid,extra_groups=[],env=dict(os.environ,HOME=str(home),TMPDIR=str(home)))
    workers.append(p)
    return p

def call(p,args,shapes):
    pickle.dump(args,p.stdin,protocol=5)
    p.stdin.flush()
    for shape in shapes:
        header=struct.pack('<'+'I'*(1+len(shape)),len(shape),*shape)
        if p.stdout.read(4)!=header[:4] or p.stdout.read(len(header)-4)!=header[4:]:
            raise ValueError('invalid return or worker error')
        size=int(np.prod(shape))
        a=np.frombuffer(p.stdout.read(8*size),dtype='<f8').reshape(shape).copy()
        if not np.isfinite(a).all():raise ValueError('nonfinite')
        yield a

def run(i,bad):
    c,A,transfers=course(i)
    S,H,W=split(A,c['threshold_perc'],c['rank'])
    data,H,W=call(cal,(c,S,H,W,A-S.toarray()-H@W),[S.data.shape,H.shape,W.shape])
    if data.min()<0 or max(abs(x).max() for x in (data,H,W))>10000:raise ValueError('factor bounds')
    S.data=data
    B=S.toarray()+H@W
    live=dict(c,**{k:np.zeros(len(A)) for k in ('delivered','predicted','squares','predicted_squares')})
    u=c['rx']/c['fractions']
    model=Optimization(c)
    model.create_problem(S,H,W,[1.]*6)
    history=[]
    for t,T in enumerate(transfers):
        live.update(step=t,transfer=T)
        x,=call(plan,(live,S,H,W),[(A.shape[1],)])
        if x.min()<0 or x.max()>c['cap']:raise ValueError('command bounds')
        z=T@x
        model.vars['x'].value=z
        model.vars['Wx'].value=W@z
        d=A@z/u
        e=model.dose.value/u
        history.append((x,z,d,e))
        for key,val in zip(('delivered','predicted','squares','predicted_squares'),(d,e,d*d,e*e)):
            live[key]+=val
    return measure(c,A,B,*map(np.array,zip(*history)),bad)

save()
try:
    src=root/'src'
    work=Path('/workspace')
    for f in work.rglob('*.py'):
        if not f.is_file() or f.is_symlink() or any(p.is_symlink() for p in f.parents):continue
        dest=src/f.relative_to(work)
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(f,dest)
    if (src/'engine/__init__.py').read_bytes():raise ValueError('initializer')
    for key in ['factors','optimization']:
        prefix=Path('/tests/'+key+'.prefix').read_bytes()
        if not (src/'engine'/(key+'.py')).read_bytes().startswith(prefix):raise ValueError('framework '+key)
        exec(compile(prefix,key,'exec'),globals())
    shutil.copyfile('/tests/worker.py',root/'worker.py')
    root.chmod(0o711)
    cal,plan=launch(32101),launch(32102)
    np.seterr(over='raise',invalid='raise')
    for row in rows:
        bad=[]
        try:
            row['metrics']=run(row['id'],bad)
            bad.extend(k for k,v in row['metrics'].items() if v>limits[k][1])
        except Exception as exc:
            bad.append(str(exc)[:140])
        row['errors']=bad
        save()
    for worker in workers:worker.stdin.close()
    deadline=time.monotonic()+15
    for worker in workers:
        if worker.wait(timeout=max(0,deadline-time.monotonic())):raise ValueError('worker exit')
    save(True)
except Exception as exc:
    print(type(exc).__name__,str(exc)[:160])
finally:
    for worker in workers:
        if worker.poll() is None:worker.kill()

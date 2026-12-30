import sys,os,hashlib,shutil,subprocess,signal,json
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
from physics import response,poses,lengths,score,names,limits,local,pool,orders
from fixtures import generate,families,family

root=Path(sys.argv[1])
def run(cases):
    src=Path('/workspace/arm')
    assert not src.is_symlink()
    for name,digest in [('cc_robot.py','9d0cf2cfa9e2969206e127d590d6343d8574d2656bd61d27f875accdf3e1ff3b'),('__init__.py',hashlib.sha256(b'').hexdigest())]:
        assert hashlib.sha256((src/name).read_bytes()).hexdigest()==digest, name
    root.chmod(0o755)
    for f in src.rglob('*.py'):
        assert f.is_file() and not f.is_symlink()
        dest=root/f.relative_to(src.parent)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dest)
        dest.chmod(0o444)
    inputs=root/'inputs'
    with inputs.open('wb') as stream:
        np.savez(stream,**{f'{i:02}_{k}':v for i,c in enumerate(cases) for k,v in c.items()})
    inputs.chmod(0o600)
    shutil.copyfile('/tests/worker.py',root/'worker.py')
    (root/'worker.py').chmod(0o444)
    with inputs.open('rb') as stream, (root/'raw').open('w+b') as raw:
        p=subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=root,user=65534,group=65534,
            extra_groups=[],stdin=stream,stdout=raw,stderr=subprocess.DEVNULL,
            start_new_session=True,env=dict(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',HOME='/tmp'))
        try:
            p.wait(timeout=510)
            raw.seek(0)
            out=raw.read()
        finally:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
    assert p.returncode==0, f'worker exit {p.returncode}'
    return np.frombuffer(out,dtype='<f8')

rows=[]
def add(family,index,errors,m):
    rows.append(dict(family=family,index=index,passed=not errors,errors=errors,metrics=m))

def main():
    cases=[generate(i) for i in range(18)]
    for c in cases:
        assert np.all((c['lag'] >= 0) & (c['lag'] <= .5))
        assert 6 <= len(c['radii']) <= 10 and np.all(c['radii'] > 0)
    data=run(cases)
    offset=0
    def take(*shape):
        nonlocal offset
        n=int(np.prod(shape))
        a=data[offset:offset+n].reshape(shape)
        offset+=n
        assert np.isfinite(a).all()
        return a
    powers=[]
    np.seterr(over='raise',invalid='raise',divide='raise')
    for i,c in enumerate(cases):
        errors=[]
        def check(key,a,b,tol=1e-8):
            if np.max(abs(a-b))>tol: errors.append(key)
        u=take(33,4,2)
        check('start',u[0],c['start'],1e-9)
        check('goal',u[-1],c['goal'],1e-9)
        for label,v in [('plan',u),('ramp',np.linspace(c['start'],c['goal'],33))]:
            q=response(v,c)
            check(label+' response',take(3,33,4,2),q)
            check(label+' lengths',take(33,4,3),lengths(v))
            T=take(3,33,37,4,4)
            ref=poses(q)
            check(label+' disks',T[...,:3,3],ref[...,:3,3])
            check(label+' rotation',T[:,:,-1,:3,:3],ref[:,:,-1,:3,:3])
        m,p=score(c,u)
        powers.append(p)
        errors.extend(k for k,v in {**limits,**dict(zip(names,local))}.items() if m[k]>v)
        errors.extend(k for k,v in [('obstacle',.54),('selfgap',3.8)] if m[k]<v)
        add(family(i),i,errors,m)
    assert offset==len(data)
    values=np.mean(powers,axis=0)**(1/orders)
    add('pooled',18,[k for k,x,y in zip(names,values,pool) if x>y],dict(zip(names,values)))
try:
    main()
except Exception as e:
    for i in range(len(rows),19):
        add(family(i) if i<18 else 'pooled',i,[type(e).__name__+' '+str(e)[:120]],{})
def counts(items):
    n=sum(r['passed'] for r in items)
    return dict(total=len(items),**{'pass':n},fail=len(items)-n)
report=dict(counts=counts(rows),families={k:counts([r for r in rows if r['family']==k]) for k in families+['pooled']},cases=rows)
Path('results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
Path('reward.txt').write_text('0.0\n' if report['counts']['fail'] else '1.0\n')

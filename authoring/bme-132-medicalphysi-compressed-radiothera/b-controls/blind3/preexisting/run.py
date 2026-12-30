import os
import sys
import json
import pickle
import signal
import subprocess
import time
import shutil
from pathlib import Path

base = Path('/tests')
sys.path.insert(0,str(base))
import numpy as np
from courses import names, course
from score import evaluate, limits

log = Path('/logs/verifier')
root = Path(sys.argv[1])
workers = []
cases = [dict(id=i,family=names[i//2],errors=['incomplete']) for i in range(12)]
trusted = {}
for name in ('factors','optimization'):
    source = (base/(name+'.prefix')).read_bytes()
    # Keep upstream code separate from both candidate interpreters.
    exec(source,trusted)


def snapshot():
    source = Path('/workspace')
    dest = root/'submission'
    dest.mkdir()
    for directory,dirs,files in os.walk(source):
        for file in files:
            path = Path(directory)/file
            if file.endswith('.py') and path.is_file() and not path.is_symlink():
                copy = dest/path.relative_to(source)
                copy.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(path,copy)
    if (dest/'engine/__init__.py').read_bytes():
        raise ValueError('initializer')
    for name in ('factors','optimization'):
        if not (dest/f'engine/{name}.py').read_bytes().startswith((base/f'{name}.prefix').read_bytes()):
            raise ValueError('framework '+name)
    return dest


def launch(dest,role,uid):
    scratch = root/role
    scratch.mkdir(mode=0o700)
    os.chown(scratch,uid,uid)
    env = dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME=str(scratch),TMPDIR=str(scratch),
               OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    p = subprocess.Popen([sys.executable,'-IB','-c',(base/'worker.py').read_text(),role],
                         stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                         cwd=dest,user=uid,group=uid,extra_groups=[],env=env)
    workers.append(p)
    return p


def ask(p,args,shapes):
    pickle.dump(args,p.stdin,protocol=5)
    p.stdin.flush()
    for shape in shapes:
        size = int(np.prod(shape))*8
        buf = p.stdout.read(size)
        if len(buf)!=size:
            raise ValueError('missing or malformed result')
        a = np.frombuffer(buf,dtype=float).reshape(shape).copy()
        if not np.isfinite(a).all():
            raise ValueError('nonfinite')
        yield a


def trial(i,cal,planner):
    c,A,transfers = course(i)
    S,H,W = trusted['split'](A,c['threshold_perc'],c['rank'])
    data,H,W = ask(cal,(c,S,H,W,A-S.toarray()-H@W),[S.data.shape,H.shape,W.shape])
    if data.min()<0 or max(abs(v).max() for v in (data,H,W))>10000:
        raise ValueError('invalid calibration')
    S.data = data
    B = S.toarray()+H@W
    u = c['rx']/c['fractions']
    history = {key:np.zeros(len(A)) for key in ('delivered','predicted','squares','predicted_squares')}
    records = []
    lifted = trusted['Optimization'](c)
    lifted.create_problem(S,H,W,[1.]*6)
    for t,T in enumerate(transfers):
        live = dict(c,step=t,transfer=T,**history)
        x, = ask(planner,(live,S,H,W),[(A.shape[1],)])
        if x.min()<0 or x.max()>c['cap']:
            raise ValueError('command bounds')
        z = T@x
        lifted.vars['x'].value = z
        lifted.vars['Wx'].value = W@z
        d,e = A@z/u,lifted.dose.value/u
        if not np.isfinite([d,e]).all():
            raise ValueError('nonfinite dose')
        for key,v in zip(history,(d,e,d*d,e*e)):
            history[key] += v
        records.append((x,z,d,e))
    return evaluate(c,A,B,*map(np.array,zip(*records)))


def run():
    dest = snapshot()
    cal,planner = launch(dest,'cal',61121),launch(dest,'plan',61122)
    for i,case in enumerate(cases):
        try:
            metrics,errors = trial(i,cal,planner)
            if metrics['Delivery'] is None:
                del metrics['Delivery']
            case.update(metrics=metrics,errors=errors)
            for key,value in metrics.items():
                if value>limits[key][1]:
                    errors.append(key)
        except (ValueError,BrokenPipeError) as exc:
            case['errors'] = [str(exc)]
            if any(p.poll()!=None for p in workers):
                break
    for p in workers:
        p.stdin.close()
    deadline = time.monotonic()+15
    for p in workers:
        if p.wait(timeout=max(0,deadline-time.monotonic())) or p.stdout.read(1):
            raise ValueError('worker exit')


def report(error):
    pooled = {}
    for key,(cap,_) in limits.items():
        values = [c['metrics'][key] for c in cases if key in c.get('metrics',{})]
        if len(values)==12:
            pooled[key] = float(np.mean(values))
            if pooled[key]>cap:
                for c in cases:
                    c['errors'].append('pooled '+key)
    families = {}
    for name in names:
        subset = [c for c in cases if c['family']==name]
        for c in subset:
            if error:
                c['errors'].append(error)
            c['pass'] = not c['errors']
        families[name] = dict(total=2,passed=sum(c['pass'] for c in subset),weight=1/6)
    count = sum(c['pass'] for c in cases)
    payload = dict(counts={'total':12,'pass':count,'fail':12-count},
                   families=families,cases=cases,pooled=pooled)
    (root/'results').write_text(json.dumps(payload,indent=2,allow_nan=False))
    shutil.copyfile(root/'results',log/'results.json')
    if count==12 and len(pooled)==6:
        (log/'reward.txt').write_text('1.0\n')


if __name__=='__main__':
    error = None
    try:
        run()
    except Exception as exc:
        error = str(exc)[:140] or type(exc).__name__
    finally:
        for p in workers:
            if p.poll() is None:
                p.kill()
        report(error)

import os, sys, subprocess, pickle, json, shutil, signal, time
from pathlib import Path
from contextlib import ExitStack, contextmanager
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from phantom import course, REGIMES
from metrics import evaluate, LIMIT, LABELS

temp = Path(sys.argv[1])
destination = Path('/logs/verifier')
cases = [dict(family=k,rep=i,errors=['incomplete']) for k in REGIMES for i in range(2)]
fatal = []
pooled = {}


def save():
    families = {}
    for k in REGIMES:
        rows = [c for c in cases if c['family']==k]
        good = sum(not row['errors'] for row in rows)
        families[k] = dict(total=2,passed=good,failed=2-good)
    passed = sum(row['passed'] for row in families.values())
    counts = {'total':len(cases),'pass':passed,'fail':len(cases)-passed}
    result = dict(counts=counts,families=families,cases=cases,pooled=pooled,errors=fatal)
    (destination/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    return passed==len(cases) and not fatal


def snapshot():
    src = Path('/workspace')
    dest = temp/'code'
    shutil.copytree(src,dest,copy_function=shutil.copyfile,
        ignore=lambda p,fs:[f for f in fs if (q:=Path(p)/f).is_symlink() or
            not (q.is_dir() or (q.is_file() and q.suffix=='.py'))])
    for p in [dest,*dest.rglob('*')]:
        p.chmod(0o755 if p.is_dir() else 0o644)
    if (dest/'engine/__init__.py').read_bytes():
        raise ValueError('initializer')
    trusted = temp/'trusted'
    trusted.mkdir(mode=0o700)
    for module in ('factors','optimization'):
        data = (root/(module+'.prefix')).read_bytes()
        if not (dest/'engine'/(module+'.py')).read_bytes().startswith(data):
            raise ValueError('framework '+module)
        (trusted/(module+'.py')).write_bytes(data)
    sys.path.insert(0,str(trusted))
    return dest


@contextmanager
def worker(src,kind,uid):
    home = temp/kind
    home.mkdir(mode=0o700)
    os.chown(home,uid,uid)
    p = subprocess.Popen([sys.executable,'-I','-B','-c',(root/'client.py').read_text(),kind],
        user=uid,group=uid,extra_groups=[],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,cwd=src,start_new_session=True,
        env=dict(os.environ,HOME=str(home),TMPDIR=str(home)))
    (temp/(kind+'.pid')).write_text(str(p.pid))
    def call(args,shapes):
        pickle.dump(args,p.stdin,protocol=5)
        p.stdin.flush()
        values = []
        for shape in shapes:
            size = int(np.prod(shape))*8
            buf = p.stdout.read(size)
            if len(buf)!=size:
                raise ValueError(kind+' incomplete response')
            arr = np.frombuffer(buf,'<f8').reshape(shape).copy()
            if not np.isfinite(arr).all():
                raise ValueError(kind+' nonfinite')
            values.append(arr)
        return values
    try:
        yield call
        p.stdin.close()
        if p.wait(timeout=15) or p.stdout.read(1):
            raise ValueError(kind+' exit')
    finally:
        try:
            os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()


def run(row,fit,plan):
    from factors import split
    from optimization import Optimization
    c,A,transfers = course(row['family'],row['rep'])
    S,H,W = split(A,c['threshold_perc'],c['rank'])
    m,n = A.shape
    args = (c,S,H,W,A-S.toarray()-H@W)
    data,H,W = fit(args,[S.data.shape,H.shape,W.shape])
    if data.min()<0 or any(np.abs(v).max()>10000 for v in (data,H,W)):
        raise ValueError('model bounds')
    S.data = data
    lift = Optimization(c)
    lift.create_problem(S,H,W,[1]*6)
    hist = {key:np.zeros(m) for key in ['delivered','predicted','squares','predicted_squares']}
    records = []
    for t,T in enumerate(transfers):
        live = dict(c,step=t,transfer=T,**hist)
        x, = plan((live,S,H,W),[(n,)])
        if np.abs(x).max()>c['cap'] or x.min()<0:
            raise ValueError('command bounds')
        z = T@x
        lift.vars['x'].value = z
        lift.vars['Wx'].value = W@z
        u = c['rx']/c['fractions']
        d,e = A@z/u,lift.dose.value/u
        records.append((x,z,d,e))
        for key,val in zip(hist,(d,e,d*d,e*e)):
            hist[key] += val
    row['scores'],row['errors'] = evaluate(c,A,S.toarray()+H@W,*map(np.array,zip(*records)))


save()
try:
    src = snapshot()
    with ExitStack() as stack:
        fit = stack.enter_context(worker(src,'fit',61001))
        plan = stack.enter_context(worker(src,'plan',61002))
        for row in cases:
            run(row,fit,plan)
            save()
    for key,limit in zip(LABELS,LIMIT[0]):
        values = [row['scores'][key] for row in cases]
        if None not in values:
            pooled[key] = float(np.mean(values))
            if pooled[key]>limit:
                fatal.append('pooled '+key)
except Exception as exc:
    fatal.append(type(exc).__name__+' '+str(exc)[:160])
if save():
    (temp/'success').touch()

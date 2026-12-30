import ast, hashlib, json, os, signal, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
root = Path('/tests')
sys.path.insert(0,str(root))
from phantom import propagate
logs = Path('/logs/verifier')
tmp = Path(sys.argv[1])
deadline = time.monotonic()+582
axes = 'Pulse Peroxide Oxygen Acidity Turnover Rate'.split()
scale = np.array([.00370,.000200,.000100,.000080,.00455,.00190])
limits = np.array([.00660,.000305,.000170,.000215,.00830,.00269])
def rms(x,axis=None):
    return np.sqrt(np.mean(np.square(x),axis=axis))

def integrity():
    for line in (root/'fixed').read_text().splitlines():
        digest,name = line.split()
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise ValueError('changed '+name)
    def chunks(p):
        return [ast.dump(x) for x in ast.parse(p.read_text()).body
                if getattr(x,'name','') in ('SimChunk','chunk_dose_rate','_make_chunks')]
    if sorted(chunks(root/'starter'))!=sorted(chunks(Path('unit_cell.py'))):
        raise ValueError('changed chunk definitions')

def memory(pid):
    try:
        p = Path('/proc')/str(pid)
        rss = int((p/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        return rss+sum(memory(i) for i in (p/f'task/{pid}/children').read_text().split())
    except OSError:
        return 0

def run(k,r,case):
    src,dst = tmp/f'{k}.npz',tmp/f'out{k}.npz'
    np.savez(src,**r)
    n = len(r['width'])
    if time.monotonic()>deadline:
        raise TimeoutError('budget exhausted')
    proc = subprocess.Popen(['python3','-IB','/tests/runner.py',src,dst,str(2*n)],
                            start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    peak = 0
    try:
        while proc.poll() is None:
            peak = max(peak,memory(proc.pid))
            if peak > 3*1024**3:
                raise MemoryError('3 GiB')
            if time.monotonic()>deadline:
                raise TimeoutError('budget exhausted')
            time.sleep(.05)
    finally:
        case['peak_bytes'] = peak
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        proc.wait()
    if proc.returncode:
        raise ValueError(f'replay exit {proc.returncode}')
    if not dst.is_file() or dst.is_symlink() or dst.stat().st_size>1000000:
        raise ValueError('invalid output')
    with zipfile.ZipFile(dst) as z:
        if sum(x.file_size for x in z.infolist())>1000000:
            raise ValueError('oversize')
    shapes = dict(dose=(n,),state=(2*n,15),flux=(2*n,3),speed=(2*n,3))
    with np.load(dst,allow_pickle=False) as data:
        arrays = [data[key] for key in shapes]
        for x,shape in zip(arrays,shapes.values()):
            if x.shape!=shape or x.dtype.kind!='f' or not np.isfinite(x).all() or x.min() < -1e-9:
                raise ValueError('invalid trace')
    return arrays

def evaluate(k,r,dose,truth,case):
    d,y,f,s = run(k,r,case)
    nom = r['nominal']
    if abs(d.sum()-nom.sum())>1e-6 or (d<.2*nom).any() or (d>3*nom).any() or (y[:,2]<=0).any():
        raise ValueError('dose or hydronium')
    yr,fr,sr = propagate(r,d,'target')
    err = np.array([np.max(abs(x)) for x in (y-yr,f-fr,np.arcsinh(s)-np.arcsinh(sr))])
    if not np.isfinite(err).all(): raise ValueError('nonfinite consistency')
    case['consistency'] = err.tolist()
    yt,ft,st = truth
    scores = np.array([rms(x) for x in ((d-dose)/dose,y[:,1]-yt[:,1],y[:,0]-yt[:,0],
        np.log10(y[:,2])-np.log10(yt[:,2]),(f-ft)/np.maximum(.002,ft.mean(0)),np.arcsinh(s)-np.arcsinh(st))])
    joint = rms(scores/scale)
    if not np.isfinite(joint): raise ValueError('invalid scores')
    case.update(scores=dict(zip(axes,scores.tolist())),joint=float(joint))
    failures = [name for name,x in zip(axes,scores>limits) if x]
    if joint>1.45: failures.append('joint')
    if not (err<=[2e-6,2e-6,2e-4]).all(): failures.append('consistency')
    case['failures'] = failures
    case['pass'] = not failures
    return scores

cases,values = [],[]
for k,(family,record,dose,truth) in enumerate(json.loads((root/'fixtures.json').read_text())):
    case = {'name':family+str(k),'family':family,'pass':False}
    cases.append(case)
    try:
        integrity()
        r = {key:np.asarray(v,float) for key,v in record.items()}
        values.append(evaluate(k,r,np.array(dose),list(map(np.array,truth)),case))
    except Exception as exc:
        case['error'] = repr(exc)[:200]
    print(case,flush=True)
pool = dict.fromkeys(['Pulse','Oxygen','Turnover','Rate','Response'])
if len(values)==12:
    ratio = rms(values,0)/scale
    for key in pool:
        pool[key] = float(rms(ratio[[1,3]]) if key=='Response' else ratio[axes.index(key)])
for key,v in pool.items():
    cases.append(dict(name=key,family='pooled',ratio=v,**{'pass':v is not None and v<=1}))
def count(rows):
    p = sum(x['pass'] for x in rows)
    return {'total':len(rows),'pass':p,'fail':len(rows)-p}
families = {f:count([x for x in cases if x['family']==f]) for f in sorted(set(x['family'] for x in cases))}
result = dict(counts=count(cases),families=families,cases=cases)
(logs/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2))
(logs/'reward.txt').write_text('0.0\n' if count(cases)['fail'] else '1.0\n')

import ast, sys, subprocess, time, tempfile, os, signal, json, shutil
from pathlib import Path
T=Path(__file__).parent
W=Path('/workspace')
sys.path.insert(0,str(T))
import numpy as np
from model import design, propagate
axes=['Pulse','Peroxide','Oxygen','Acidity','Turnover','Rate']
scales=np.array([0.00370, 0.000200, 0.000100, 0.000080, 0.00455, 0.00190])
individual=np.array([0.00660, 0.000305, 0.000170, 0.000215, 0.00830, 0.00269])
limits=np.array([2e-6,2e-6,2e-4])
cases=[]
scores=[]
deadline=time.monotonic()+565

def require(ok,reason):
    if not ok:
        raise ValueError(reason)

def integrity():
    for name in ('bench.py','water.py','rates.py','water.toml','yields.csv'):
        require((T/name).read_bytes()==(W/name).read_bytes(),name)
    def chunks(path):
        return {n.name:ast.dump(n) for n in ast.parse((path/'unit_cell.py').read_text()).body
                if getattr(n,'name',None) in ('SimChunk','_make_chunks','chunk_dose_rate')}
    require(chunks(T)==chunks(W),'chunk definitions')

def run(r,folder,case):
    src,out,marker=[folder/s for s in ('record.npz','out.npz','rss')]
    np.savez(src,**r)
    original=src.read_bytes()
    proc=subprocess.Popen([sys.executable,'-B',T/'launch.py',src,out,marker],cwd=W,
                          start_new_session=True,stdout=subprocess.DEVNULL)
    peak=0
    try:
        while proc.poll() is None:
            require(time.monotonic()<deadline,'timeout')
            rss=0
            for path in Path('/proc').glob('[0-9]*/stat'):
                try:
                    fields=path.read_text().rsplit(')',1)[1].split()
                    if int(fields[2])==proc.pid:
                        rss+=int(fields[21])*os.sysconf('SC_PAGE_SIZE')//1024
                except (OSError,IndexError,ValueError):
                    pass
            peak=max(peak,rss)
            require(peak<=3*1024**2,'memory')
            time.sleep(.1)
    finally:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    require(proc.returncode==0 and marker.exists(),'execution')
    case['peak_kib']=max(peak,int(marker.read_text()))
    require(case['peak_kib']<=3*1024**2,'memory')
    integrity()
    require(src.read_bytes()==original,'input changed')
    require(out.is_file() and not out.is_symlink() and out.stat().st_size<100000,'output')
    n=len(r['width'])
    shapes=dict(dose=(n,),state=(2*n,15),flux=(2*n,3),speed=(2*n,3))
    with np.load(out,allow_pickle=False) as f:
        require(sorted(f.files)==sorted(shapes),'keys')
        z={key:f[key] for key in shapes}
    for key,x in z.items():
        require(x.shape==shapes[key] and x.dtype==np.float64 and np.isfinite(x).all(),key)
    return z

def rms(x):
    return np.sqrt(np.mean(np.square(x),axis=0))

def check(k,case):
    integrity()
    with np.load(T/f'case{k}.npz') as f:
        truth={key:f[key] for key in ('dose','state','flux','speed')}
        r={key:f[key] for key in f.files if key not in truth}
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as tmp:
        z=run(r,Path(tmp),case)
    d=z['dose']
    nom=r['nominal']
    case['total_error']=float(abs(d.sum()-nom.sum()))
    require(case['total_error']<=1e-6 and np.all((d>=.2*nom)&(d<=3*nom)),'dose')
    require(all(z[key].min()>=-1e-9 for key in ('state','flux','speed'))
            and z['state'][:,2].min()>0,'positivity')
    own=propagate(r,d)
    def rate(x):
        return np.arcsinh(x['speed'])
    consistency=np.array([abs(z[key]-own[key]).max() for key in ('state','flux')]+
                         [abs(rate(z)-rate(own)).max()])
    case['consistency']=consistency.tolist()
    y,b=z['state'],truth['state']
    diff=[d/truth['dose']-1,y[:,1]-b[:,1],y[:,0]-b[:,0],np.log10(y[:,2]/b[:,2]),
          (z['flux']-truth['flux'])/np.maximum(.002,truth['flux'].mean(0)),rate(z)-rate(truth)]
    s=np.array([rms(x.ravel()) for x in diff])
    require(np.isfinite(s).all(),'nonfinite scores')
    case['scores']=dict(zip(axes,s.tolist()))
    case['joint']=float(rms(s/scales))
    scores.append(s)
    require(np.all(consistency<=limits),'physics')
    require(np.all(s<=individual),'individual bounds')
    require(case['joint']<=1.45,'joint bound')

for k,(family,*_) in enumerate(design):
    c=dict(name=f'record-{k}',family=family)
    try:
        require(time.monotonic()<deadline,'timeout')
        check(k,c)
        c['pass']=True
    except Exception as e:
        c.update({'pass':False,'error':str(e)[:180]})
    cases.append(c)
s=rms(np.array(scores)) if len(scores)==len(design) else None
checks = {}
if s is not None:
    pulse, peroxide, oxygen, acidity, turnover, rate = s / scales
    checks = dict(Pulse=pulse, Oxygen=oxygen, Turnover=turnover, Rate=rate,
                  PeroxideAcidity=rms([peroxide, acidity]))
cases.append({'name':'pooled','family':'pooled','pass':bool(checks and max(checks.values())<=1),
              'ratios':checks, 'scores':None if s is None else dict(zip(axes,s.tolist()))})
def counts(rows):
    p=sum(c['pass'] for c in rows)
    return {'total':len(rows),'pass':p,'fail':len(rows)-p}
families={f:counts([c for c in cases if c['family']==f]) for f in sorted({c['family'] for c in cases})}
Path('results.json').write_text(json.dumps(dict(counts=counts(cases),families=families,cases=cases),indent=2,allow_nan=False))
Path('reward.txt').write_text('1.0\n' if all(c['pass'] for c in cases) else '0.0\n')

import ast,json,sys,subprocess,time,signal,os,hashlib,zipfile
from pathlib import Path
from physics import plans,propagate,np

work=Path('/workspace')
tmp=Path(sys.argv[1])
logs=Path('/logs/verifier')
start=time.monotonic()
axes='pulse peroxide oxygen acidity turnover rate'.split()
limits=np.array([0.0081, 0.00060, 0.00039, 0.00068, 0.0106, 0.0060])
pooled=np.array([0.0061, 0.00034, 0.00022, 0.00029, 0.0070, 0.0038])
cases=[]
scores=[]

def require(cond,reason):
    if not cond: raise ValueError(reason)

def integrity():
    for name in ('bench.py','water.py','rates.py','water.toml','yields.csv'):
        p=work/name
        require(not p.is_symlink() and p.read_bytes()==Path(name).read_bytes(),name)
    def chunks(path):
        return [ast.dump(n) for n in ast.parse(path.read_bytes()).body
                if getattr(n,'name','') in ('SimChunk','chunk_dose_rate','_make_chunks')]
    require(chunks(work/'unit_cell.py')==chunks(Path('unit_cell.py')),'chunks')

def execute(r,k):
    inp,out=tmp/f'{k}.npz',tmp/f'{k}-out.npz'
    np.savez(inp,**r)
    before=inp.read_bytes()
    p=subprocess.Popen([sys.executable,'-IB','/tests/run.py',inp,out],cwd=work,
                       start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    peak=0
    try:
        while p.poll() is None:
            require(time.monotonic()-start<568,'verification budget')
            rss=0
            for path in Path('/proc').glob('[0-9]*/stat'):
                try:
                    fields=path.read_text().rsplit(')',1)[1].split()
                    if int(fields[2])==p.pid: rss+=int(fields[21])*os.sysconf('SC_PAGE_SIZE')
                except (OSError,IndexError,ValueError): pass
            peak=max(peak,rss)
            require(peak<=3*1024**3,'working memory')
            time.sleep(.08)
        require(p.returncode==0,f'replay exit {p.returncode}')
    finally:
        try: os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        p.wait()
    require(inp.read_bytes()==before,'input changed')
    integrity()
    require(out.is_file() and not out.is_symlink() and out.stat().st_size<1000000,'output file')
    with zipfile.ZipFile(out) as z:
        require(sum(i.file_size for i in z.infolist())<1000000,'output size')
    with np.load(out,allow_pickle=False) as a:
        return [a[key] for key in ('dose','state','flux','speed')],peak

def evaluate(k,case):
    integrity()
    r={p.stem.split('-',1)[1]:np.load(p,allow_pickle=False)
       for p in Path('fixtures').glob(f'{k}-*.npy')}
    D,S,F,V=[r.pop(key) for key in ('truth','state','flux','speed')]
    (d,s,f,v),case['peak_bytes']=execute(r,k)
    for got,want in zip((d,s,f,v),(D,S,F,V)):
        require(got.shape==want.shape and got.dtype.kind=='f' and np.isfinite(got).all(),'array interface')
    nom=r['nominal']
    require(abs(d.sum()-nom.sum())<=1e-6 and np.all((d>=.2*nom)&(d<=3*nom)),'dose constraints')
    require(min(s.min(),f.min(),v.min())>=-1e-9 and s[:,2].min()>0,'physical domain')
    T=np.arcsinh
    delta=[(d-D)/D,s[:,1]-S[:,1],s[:,0]-S[:,0],np.log10(s[:,2]/S[:,2]),
           (f-F)/np.maximum(.002,F.mean(0)),T(v)-T(V)]
    errors=np.array([np.sqrt(np.mean(x*x)) for x in delta])
    require(np.isfinite(errors).all(),'score overflow')
    scores.append(errors)
    case['rms']=dict(zip(axes,errors.tolist()))
    a,b,c=propagate(r,d,r['target'])
    consistency=np.array([abs(s-a).max(),abs(f-b).max(),abs(T(v)-T(c)).max()])
    case['consistency']=consistency.tolist()
    require(np.all(consistency<=[2e-6,2e-6,2e-4]),'physical consistency')
    return errors

def record(family,k,limit):
    case=dict(family=family,index=k,passed=False)
    then=time.monotonic()
    try:
        if k<12: errors=evaluate(k,case)
        else:
            require(len(scores)==12,'incomplete records')
            errors=np.sqrt(np.mean(np.square(scores),axis=0))
            case['rms']=dict(zip(axes,errors.tolist()))
        case['failed_axes']=[key for key,x,y in zip(axes,errors,limit) if x>y]
        case['passed']=not case['failed_axes']
    except Exception as exc:
        case['error']=str(exc)[:250]
    case['seconds']=round(time.monotonic()-then,4)
    cases.append(case)
    print(case,flush=True)

def counts(rows):
    n=sum(c['passed'] for c in rows)
    return dict(total=len(rows),**{'pass':n},fail=len(rows)-n)
for k,plan in enumerate(plans): record(plan[0],k,limits)
record('pooled',12,pooled)
families={f:counts([c for c in cases if c['family']==f]) for f in sorted(set(c['family'] for c in cases))}
result=dict(counts=counts(cases),families=families,cases=cases)
(logs/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
(logs/'reward.txt').write_text('1.0\n' if not result['counts']['fail'] else '0.0\n')

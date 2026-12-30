import ast, hashlib, json, os, signal, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np

root=Path('/tests')
temp=Path(sys.argv[1])
logs=Path('/logs/verifier')
deadline=time.monotonic()+585
axes='Pulse Peroxide Oxygen Acidity Turnover Rate'.split()
limits=np.array([.0100,.00081,.00055,.00092,.0100,.0079])
pooled=np.array([.0078,.00048,.00032,.00052,.0070,.0056])
def require(ok,why):
    if not ok:
        raise ValueError(why)

def integrity():
    for line in (root/'hashes').read_text().splitlines():
        digest,name=line.split()
        require(hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name+' changed')
    tree=ast.parse(Path('unit_cell.py').read_text())
    nodes={getattr(n,'name',''):n for n in tree.body}
    for line in (root/'chunks').read_text().splitlines():
        digest,name=line.split()
        require(hashlib.sha256(ast.dump(nodes[name]).encode()).hexdigest()==digest,name+' changed')
    require(any(getattr(n,'name','')=='reconstruct' for n in nodes['UnitCell'].body),'missing reconstruct')
    require(Path('ode_functions_solver.py').is_file(),'missing solver')

def memory(pid):
    total=0
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if os.getpgid(int(proc.name))==pid:
                total+=int((proc/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        except (OSError,IndexError):
            pass
    return total

def run(r,case):
    src=temp/(str(case['id'])+'.npz')
    dst=temp/(str(case['id'])+'-out.npz')
    np.savez(src,**r)
    original=src.read_bytes()
    start=time.monotonic()
    proc=subprocess.Popen([sys.executable,'-B','bench.py',src,dst],start_new_session=True,
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,stdin=subprocess.DEVNULL)
    peak=0
    try:
        while proc.poll() is None:
            peak=max(peak,memory(proc.pid))
            require(peak<=3*1024**3,'memory')
            require(time.monotonic()<deadline,'timeout')
            time.sleep(.05)
        require(proc.returncode==0,'driver exit '+str(proc.returncode))
    finally:
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        proc.wait()
        case.update(seconds=time.monotonic()-start,peak_bytes=peak)
    integrity()
    require(src.read_bytes()==original,'input modified')
    require(dst.is_file() and not dst.is_symlink() and dst.stat().st_size<1000000,'invalid result')
    with zipfile.ZipFile(dst) as z:
        require(sum(i.file_size for i in z.infolist())<1000000,'oversized data')
    n=len(r['nominal'])
    arrays=[]
    with np.load(dst,allow_pickle=False) as z:
        for key,shape in zip(['dose','state','flux','speed'],[(n,),(2*n,15),(2*n,3),(2*n,3)]):
            v=z[key]
            require(v.shape==shape and v.dtype.kind=='f' and np.isfinite(v).all(),key)
            arrays.append(v)
    return arrays

def evaluate(case,k):
    r,true=generate(k)
    d,y,f,s=run(r,case)
    nom=r['nominal']
    require(abs(d.sum()-nom.sum())<=1e-6 and (d>=.2*nom).all() and (d<=3*nom).all(),'dose conservation/bounds')
    require(min(y.min(),f.min(),s.min())>=-1e-9 and y[:,2].min()>0,'positivity')
    a,b,c=propagate(r,d,'target')
    discrepancy=[float(np.max(abs(x))) for x in (y-a,f-b,np.arcsinh(s)-np.arcsinh(c))]
    case['consistency']=discrepancy
    a,b,c=propagate(r,true,'target')
    diff=[(d-true)/true,y[:,1]-a[:,1],y[:,0]-a[:,0],np.log10(y[:,2])-np.log10(a[:,2]),
          (f-b)/np.maximum(.002,b.mean(axis=0)),np.arcsinh(s)-np.arcsinh(c)]
    scores=np.array([np.sqrt(np.mean(x*x)) for x in diff])
    require(np.isfinite(scores).all(),'invalid metrics')
    case['scores']=dict(zip(axes,scores.tolist()))
    case['failed']=[name for name,e,m in zip(axes,scores,limits) if e>m]
    case['failed'] += [name for name,e,m in zip(['state','flux','speed'],discrepancy,[2e-6,2e-6,2e-4]) if e>m]
    case['pass']=not case['failed']
    return scores

cases=[]
scores=[]
try:
    integrity()
    sys.path.extend(['/tests','/workspace'])
    from workload import generate,propagate,design
    issue=None
except Exception as exc:
    issue=str(exc)
for k in range(12):
    case={'id':k,'family':design[k][0] if issue is None else 'integrity','pass':False}
    cases.append(case)
    try:
        require(issue is None,issue)
        require(time.monotonic()<deadline,'timeout')
        scores.append(evaluate(case,k))
    except Exception as exc:
        case['error']=str(exc)[:200]
    print(json.dumps(case),flush=True)
aggregate={'id':12,'family':'pooled','pass':False}
if len(scores)==12:
    rms=np.sqrt(np.mean(np.square(scores),axis=0))
    aggregate.update(scores=dict(zip(axes,rms.tolist())),failed=[n for n,x,m in zip(axes,rms,pooled) if x>m])
    aggregate['pass']=not aggregate['failed']
else:
    aggregate['error']='incomplete records'
cases.append(aggregate)
def counts(rows):
    p=sum(c['pass'] for c in rows)
    return {'total':len(rows),'pass':p,'fail':len(rows)-p}
families={key:counts([c for c in cases if c['family']==key]) for key in sorted({c['family'] for c in cases})}
(logs/'results.json').write_text(json.dumps(dict(counts=counts(cases),families=families,cases=cases),allow_nan=False,indent=2))
if not counts(cases)['fail']:
    (logs/'reward.txt').write_text('1.0\n')

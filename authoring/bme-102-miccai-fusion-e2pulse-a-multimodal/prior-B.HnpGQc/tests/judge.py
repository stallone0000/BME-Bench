import ast,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
import numpy as np
sys.path[:0]=['/tests','/opt/decoder']
from signals import names,record
from score import axes,bounds,measure

tmp=Path(sys.argv[1])
ref=Path('/opt/decoder')
work=Path('/workspace')
cases=[]
families={}
def check(name,family,ok,**info):
    families[family]=families.get(family,True) and bool(ok)
    cases.append(dict(name=name,family=family,**{'pass':bool(ok)},**info))

def intact():
    for row in Path('/tests/hashes').read_text().splitlines():
        h,path=row.split()
        original=(ref/path).read_bytes()
        if hashlib.sha256(original).hexdigest()!=h:
            return False
        submitted=(work/path).read_bytes()
        if path in ['decode.py','weights.bin']:
            if submitted!=original:
                return False
        elif path.endswith(('data_loader.py','model_handler.py')):
            def methods(src):
                return {(cls.name,m.name):ast.dump(m) for cls in ast.parse(src).body
                        if isinstance(cls,ast.ClassDef) for m in cls.body
                        if isinstance(m,ast.FunctionDef)}
            target=methods(submitted)
            for key, method in methods(original).items():
                if key not in target:
                    return False
                editable = key in {('FusionDataset','demix'), ('FusionGenerator','condition')}
                if editable == (target[key] == method):
                    return False
    return True

def execute(data):
    with (tmp/'input').open('wb') as f:
        np.savez(f,**{k:np.stack([a[k] for a in data]) for k in data[0]})
    limit=61*1925*8
    peak=0
    with (tmp/'input').open('rb') as src,(tmp/'out').open('wb') as dst:
        start=time.monotonic()
        proc=subprocess.Popen([sys.executable,'-IB','-c',Path('/tests/worker.py').read_text()],
            stdin=src,stdout=dst,stderr=subprocess.DEVNULL,cwd=work,
            user=65534,group=65534,extra_groups=[],start_new_session=True)
        try:
            while proc.poll() is None:
                rss=0
                for path in Path('/proc').glob('[0-9]*/statm'):
                    try:
                        if os.getpgid(int(path.parent.name))==proc.pid:
                            rss+=int(path.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                    except (OSError,IndexError):
                        continue
                peak=max(peak,rss)
                if peak>3*2**30 or time.monotonic()-start>570 or dst.tell()>limit:
                    raise RuntimeError('resource limit')
                time.sleep(.04)
        finally:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        if proc.returncode or dst.tell()!=limit:
            raise ValueError('worker failure')
    out=np.fromfile(tmp/'out','<f8').reshape(61,1925)
    if not np.isfinite(out).all() or abs(out[:,-5:]).max()>5:
        raise ValueError('output')
    check('execution','interface',True,peak_bytes=peak,seconds=time.monotonic()-start)
    return out

def run():
    if not intact():
        raise ValueError('frozen files')
    import decode
    net=decode.load()
    fixtures=[record(i,j) for i in range(12) for j in range(5)]
    order=list(np.random.default_rng(24711).permutation(60))
    out=execute([fixtures[i][0] for i in order+[order[8]]])
    check('replay','interface',np.array_equal(out[-1],out[8]))
    errors=[]
    for i,(_,y,d) in enumerate(fixtures):
        row=out[order.index(i)]
        p=decode.decode(net,row[:960],row[960:1920])
        if not np.isfinite(p).all():
            raise ValueError('decoder nonfinite')
        err,limits=measure(y,p,d,row[-5:])
        if not np.isfinite(err).all():
            raise ValueError('nonfinite metrics')
        errors.append(err)
        group=names[i//5]
        check(group+str(i%5),group,np.all(np.array(limits)<=[3.10,.76,1]),
              integrity=[float(x) for x in limits],errors=dict(zip(axes,err)))
    for i,group in enumerate(names+['pooled']):
        means=np.mean(errors if i==12 else errors[5*i:5*i+5],axis=0)
        for key,x,b in zip(axes,means,bounds[int(i!=12)]):
            check(group+'_'+key,group,x<=b,value=x,limit=b)

try:
    run()
except Exception as exc:
    check('execution','interface',False,error=type(exc).__name__,detail=str(exc)[:150])
n=len(cases)
p=sum(c['pass'] for c in cases)
Path('results.json').write_text(json.dumps(dict(counts={'total':n,'pass':p,'fail':n-p},
    families=families,cases=cases),allow_nan=False,indent=2))
Path('reward.txt').write_text('1.0\n' if p==n else '0.0\n')

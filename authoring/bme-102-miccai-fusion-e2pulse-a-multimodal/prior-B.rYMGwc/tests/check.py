import ast, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path
sys.path[:0]=['/tests','/opt/decoder']
from capture import REGIMES,record,SEEDS
from score import evaluate,LIMIT,GROUP
import numpy as np

logs=Path('/logs/verifier')
cases=[]
families={}
def check(name,passed,**meta):
    cases.append(dict(name=name,**{'pass':bool(passed)},**meta))
    families[name]=bool(passed)

def verify_source():
    for line in Path('/tests/manifest').read_text().splitlines():
        digest,path=line.split()
        original=Path('/opt/decoder',path)
        source=Path('/workspace',path)
        if hashlib.sha256(original.read_bytes()).hexdigest()!=digest:
            raise ValueError('changed reference')
        if path in ('decode.py','weights.bin','train_utils/__init__.py'):
            if source.read_bytes()!=original.read_bytes():
                raise ValueError('changed '+path)
        elif path.endswith(('data_loader.py','model_handler.py')):
            def operations(file):
                return {(c.name,f.name):ast.dump(f) for c in ast.parse(file.read_bytes()).body
                        if isinstance(c,ast.ClassDef) for f in c.body if isinstance(f,ast.FunctionDef)
                        }
            base, submitted = operations(original), operations(source)
            hook = ('FusionDataset','demix') if path.endswith('data_loader.py') else ('FusionGenerator','condition')
            if hook not in submitted or submitted[hook] == base.pop(hook):
                raise ValueError('missing implementation of '+hook[1])
            if not base.items() <= submitted.items():
                raise ValueError('changed network or dataset')

def execute(inputs):
    # Keep only the measurement stream visible to the worker.
    with open('inputs','wb') as dest:
        for data in inputs:
            for x in data.values():
                np.save(dest,x,allow_pickle=False)
    expected=61*1925*8
    peak=0
    start=time.monotonic()
    with open('inputs','rb') as inp,open('outputs','wb') as out:
        proc=subprocess.Popen([sys.executable,'-IB','-c',Path('/tests/worker.py').read_text()],
            stdin=inp,stdout=out,cwd='/workspace',user=65534,group=65534,extra_groups=[],
            start_new_session=True)
        try:
            while proc.poll() is None:
                if time.monotonic()-start>570:
                    raise TimeoutError('570 s')
                rss=0
                for file in Path('/proc').glob('[0-9]*/status'):
                    try:
                        info=dict(line.split(':',1) for line in file.read_text().splitlines() if ':' in line)
                        if int(info['Uid'].split()[0])==65534:
                            rss+=int(info.get('VmRSS','0').split()[0])
                    except (OSError,KeyError):
                        continue
                peak=max(peak,rss)
                if peak>3*1024**2:
                    raise MemoryError('3 GiB')
                if out.tell()>expected:
                    raise ValueError('excess stdout')
                time.sleep(.025)
            if proc.returncode or out.tell()!=expected:
                raise ValueError('worker exit %d or missing vectors'%proc.returncode)
        finally:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    x=np.fromfile('outputs','<f8').reshape(61,1925)
    if not np.isfinite(x).all() or (abs(x[:,1920:])>5).any():
        raise ValueError('invalid output values')
    check('execution',True,peak_kib=peak,seconds=time.monotonic()-start)
    check('replay',np.array_equal(x[17],x[-1]))
    return x[:-1]

def run():
    verify_source()
    import decode
    net=decode.load()
    suite=[(name,*record(name,s)) for name in REGIMES for s in SEEDS[name]]
    assert len(suite)==60
    data=[row[1] for row in suite]
    outputs=execute(data+[data[17]])
    errors=[]
    for i,((name,_,truth),x) in enumerate(zip(suite,outputs)):
        e,r,d=np.split(x,[960,1920])
        p=decode.decode(net,e,r)
        if not np.isfinite(p).all():
            raise ValueError('nonfinite decoder output')
        m,h=evaluate(p,(e,r,d),truth)
        if not np.isfinite(m).all():
            raise ValueError('nonfinite metric')
        errors.append(m)
        cases.append({'name':name+'-'+str(i%5),'pass':bool(np.all(h<=[3.10,.71,1])),
                      'errors':m.tolist(),'integrity':h.tolist()})
    families['integrity']=all(c['pass'] for c in cases[-60:])
    for i,name in enumerate([*REGIMES,'pooled']):
        limit=GROUP if i<12 else LIMIT
        mean=np.mean(errors[5*i:5*i+5] if i<12 else errors,axis=0)
        check(name,np.all(mean<=limit),mean=mean.tolist(),limits=limit.tolist())

try:
    run()
except Exception as exc:
    check('failure',False,error=type(exc).__name__+' '+str(exc)[:200])
n=len(cases)
k=sum(c['pass'] for c in cases)
result={'counts':{'total':n,'pass':k,'fail':n-k},'families':families,'cases':cases}
(logs/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2))
(logs/'reward.txt').write_text('1.0\n' if k==n==75 else '0.0\n')

import ast,hashlib,io,json,os,shutil,signal,struct,subprocess,sys,tempfile,threading
from pathlib import Path
import numpy as np
sys.path.append('/tests')
from phantom import clip,REGIMES

root=Path('/workspace')
logs=Path('/logs/verifier')
stock=Path(tempfile.gettempdir())/'stock'
axes=('pulse','increment','contrast','response','rate','change')
limits = np.array([
    [0.00225, 0.0034, 0.00415, 0.000033, 0.016, 0.023],
    [0.00275, 0.0046, 0.0055, 0.000098, 0.0215, 0.0325],
])
cases=[]
peak=0
def check(name,ok,**details):
    cases.append(dict(name=name,**{'pass':bool(ok)},**details))

def syntax(path):
    tree=ast.parse(path.read_bytes())
    parent=tree
    name='restore'
    if path.stem=='reader':
        parent,=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Reader']
        name='rate'
    node,=[n for n in parent.body if isinstance(n,ast.FunctionDef) and n.name==name]
    node.body=[]
    return ast.dump(tree)

def integrity():
    for f in ('loader.py','reader.py'):
        assert syntax(root/f)==syntax(stock/f),f
    assert (root/'scan.py').read_bytes()==(stock/'scan.py').read_bytes()
    assert hashlib.sha256((root/'calibration.bin').read_bytes()).hexdigest()=='9d5f0c9946f411b1027d7b4ef3e5161258f82033e9432c67a287c2d9ca501ef5'

def scores(p,q,h,b,r,g):
    def rel(x,y): return np.linalg.norm(x-y)/np.linalg.norm(y)
    def center(x): return x-x.mean(1,keepdims=True)
    def change(x): return x[15:]-x[:-15]
    u,v=h-h.mean(),b-b.mean()
    return np.array([rel(p,q),rel(np.diff(p,axis=0),np.diff(q,axis=0)),rel(center(p),center(q)),
        1-u@v/max(1e-15,np.linalg.norm(u)*np.linalg.norm(v)),np.abs(r-g).mean(),
        np.abs(change(r)-change(g)).mean()])

def monitor(worker,stop):
    global peak
    while not stop.is_set():
        kb=0
        for f in Path('/proc').glob('[0-9]*/stat'):
            try:
                if int(f.read_text().rsplit(')',1)[1].split()[2]) in (worker.pid,os.getpgrp()):
                    for line in f.with_name('smaps_rollup').read_text().splitlines():
                        if line.startswith('Pss:'): kb+=int(line.split()[1])
            except (OSError,ValueError,IndexError): continue
        peak=max(peak,kb)
        if peak>=3*1024**2:
            os.killpg(worker.pid,signal.SIGKILL)
            return
        stop.wait(.08)

def run():
    shutil.copytree('/tests/stock',stock)
    integrity()
    check('integration',True)
    shutil.copy(root/'calibration.bin',stock)
    sys.path.insert(0,str(stock))
    import reader
    net=reader.calibrated()
    worker=subprocess.Popen([sys.executable,'-IB','/tests/worker.py'],cwd=root,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,start_new_session=True)
    stop=threading.Event()
    thread=threading.Thread(target=monitor,args=(worker,stop),daemon=True)
    thread.start()
    def send(buf):
        worker.stdin.write(buf)
        worker.stdin.flush()
    def trial(i,j):
        s,q,g=clip(i,j)
        buf=io.BytesIO()
        np.savez(buf,**s)
        send(struct.pack('<I',buf.tell())+buf.getvalue())
        p=np.frombuffer(worker.stdout.read(5120),float).reshape(160,4)
        assert np.isfinite(p).all() and np.max(abs(p))<=3 and p.std(0).min()>=1e-6,'invalid pulse'
        h=reader.response_of(net,s,p)
        send(h.tobytes())
        r=np.frombuffer(worker.stdout.read(960),float)
        assert r.shape==(120,) and np.isfinite(r).all() and r.min()>=40 and r.max()<=200,'invalid rate'
        return p,r,scores(p,q,h,reader.response_of(net,s,q),r,g)
    try:
        data=np.empty((16,3,6))
        saved={}
        for i,name in enumerate(REGIMES):
            for j in range(3):
                p,r,e=trial(i,j)
                assert np.isfinite(e).all()
                data[i,j]=e
                check(f'{name}/{j}',True,errors=dict(zip(axes,e)))
                if j==1: saved[i]=(p,r)
        for i in (14,0,8):
            p,r,_=trial(i,1)
            check(f'replay/{i}',all(np.array_equal(x,y) for x,y in zip((p,r),saved[i])))
        worker.stdin.close()
        assert not worker.stdout.read(1) and worker.wait()==0
        integrity()
        assert 0<peak<3*1024**2
        for i,name in enumerate((*REGIMES,'pooled')):
            values=data[i].mean(0) if i<16 else data.mean((0,1))
            for axis,value,limit in zip(axes,values,limits[int(i<16)]):
                check(name+'/'+axis,value<=limit,value=value,limit=limit)
        check('execution',True)
    finally:
        stop.set()
        thread.join()
        try: os.killpg(worker.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        worker.wait()

def deadline(*args): raise TimeoutError()
signal.signal(signal.SIGALRM,deadline)
signal.alarm(570)
try: run()
except BaseException as exc:
    check('execution',False,error=type(exc).__name__+' '+str(exc)[:180])
signal.alarm(0)
names=['integration','execution']+[f'replay/{i}' for i in (14,0,8)]
names+=[f'{name}/{k}' for name in REGIMES for k in range(3)]
names+=[name+'/'+axis for name in (*REGIMES,'pooled') for axis in axes]
for name in names:
    if not any(c['name']==name for c in cases): check(name,False,skipped=True)
def counts(rows):
    n=sum(c['pass'] for c in rows)
    return {'total':len(rows),'pass':n,'fail':len(rows)-n}
families={key:counts([c for c in cases if c['name'].split('/')[0]==key])
          for key in (*REGIMES,'pooled','integration','execution','replay')}
(logs/'results.json').write_text(json.dumps(dict(counts=counts(cases),families=families,cases=cases,peak_kib=peak),indent=2))
if not counts(cases)['fail']: (logs/'reward.txt').write_text('1.0\n')

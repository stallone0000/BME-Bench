import sys, os, hashlib, subprocess, tempfile, io, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phantom import generate,grid,project,np,Rotation,map_coordinates

POOL = np.array([.0081,.176,.31,.0048,.00596])
LOCAL = np.array([.01055,.19,.336,.00545,.0071])
SEEDS = [4392,2465,59192,109062]
root = Path('/workspace')
parent = Path(__file__).resolve().parent
def metrics(inputs,truth,result):
    images,state,clean = truth
    x,p,pred = result
    def rel(a,b):
        return np.linalg.norm(a-b)/np.linalg.norm(b)
    d = x[1]-x[0]
    f = images[1]-images[0]
    g = grid(f.shape)
    def move(a):
        return np.array([g@Rotation.from_rotvec(q[:3]).as_matrix().T+q[3:6] for q in a[1:]])
    def edges(x):
        return np.concatenate([np.diff(x,axis=i).ravel() for i in range(3)])
    return [rel(x,images),rel(d,f),rel(edges(d),edges(f)),rel(pred,clean),
            np.sqrt(np.mean(np.sum((move(p)-move(state))**2,axis=-1)))]

def require(ok):
    if not ok:
        raise ValueError("contract violation")

def receive(child, shape, dtype=float):
    n = int(np.prod(shape))*np.dtype(dtype).itemsize
    data = child.stdout.read(n)
    require(len(data)==n)
    result = np.frombuffer(data,dtype=dtype).reshape(shape)
    require(np.isfinite(result).all())
    return result

def send(child,*args):
    for a in args:
        data = io.BytesIO()
        np.save(data,a,allow_pickle=False)
        child.stdin.write(data.tell().to_bytes(8,"little"))
        child.stdin.write(data.getbuffer())
    child.stdin.flush()

def test_pull(child):
    rng = np.random.default_rng(91642)
    for i,shape in enumerate([(9,12,7),(16,16,12),(20,16,12)]):
        v = rng.normal(size=shape)+1j*rng.normal(size=shape)
        a = np.eye(4)
        if i:
            a[:3,:3] = Rotation.from_rotvec(rng.uniform(-.11,.11,3)).as_matrix()
            a[:3,3] = rng.uniform(-1,1,3)
        send(child,v,a)
        q = a[:3,:3]@np.indices(shape).reshape(3,-1)+a[:3,3,None]
        expected = map_coordinates(v,q,order=1,mode='grid-constant')
        require(abs(receive(child,(v.size,),complex)-expected).max()<=1e-9)

def one(child, seed, j):
    args,truth = generate(seed,j)
    maps,mask,condition,sigma,k = args
    send(child,*args)
    x = receive(child,truth[0].shape)
    state = receive(child,(8,10))
    pred = receive(child,k.shape,complex)
    require((x>=0).all() and x.max()<=2)
    require((state[0]==0).all() and (abs(state)<=[.3]*3+[3]*3+[1.5]+[.15]*3).all())
    require(abs(pred-project(x,state,maps,mask,condition)).max()<=1e-8)
    return metrics(args,truth,(x,state,pred))

def verify(seeds):
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for line in (parent/'fixed.sha256').read_text().splitlines():
            h,file = line.split()
            require(hashlib.sha256((root/file).read_bytes()).hexdigest()==h)
        for p in [root/'pipeline.py',*(root/'mrtk').rglob('*.py')]:
            require(p.is_file() and not p.is_symlink())
            dst = work/p.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(p.read_bytes())
            dst.chmod(0o644)
        for d in (work,*work.rglob('*')):
            if d.is_dir():
                d.chmod(0o755)
        cmd = [sys.executable,'-I','-B','-c',(parent/'worker.py').read_text()]
        child = subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=work,
                                 user=65534,group=65534,extra_groups=[],env=dict(os.environ,HOME='/tmp'))
        values = []
        try:
            test_pull(child)
            for j in range(12):
                row = np.mean([one(child,s,j) for s in seeds],axis=0)
                values.append(row)
                print(j,*row,flush=True)
            child.stdin.close()
            require(child.wait(timeout=10)==0)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    pool = np.mean(values,0)
    peak = np.max(values,0)
    print('pool',*pool)
    print('peak',*peak)
    print('seconds',time.monotonic()-start)
    return bool((pool<=POOL).all() and (peak<=LOCAL).all())

if __name__=='__main__':
    sys.exit(0 if verify(SEEDS) else 1)

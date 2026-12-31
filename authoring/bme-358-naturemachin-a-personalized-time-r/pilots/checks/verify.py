import sys, time, hashlib, pathlib, subprocess, tempfile, json
from pathlib import Path
start=time.monotonic()
root=Path('/workspace')
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import numpy as np
from phantom import make,REGIMES
from metrics import metrics
from limits import POOL,WORST

def evaluate(seed):
    src=(root/'model.py').read_bytes()
    tag=b'# === INVERSE ===\n'
    frozen=src[:src.index(tag)+len(tag)]
    for data,digest in [(frozen,'2207f768ce4680107201093b5fe88a4f698bd1d49494b8ecbf1f956241a13b60'),
                        ((root/'atlas.npz').read_bytes(),'95798c619093e0d474ab0083503aef3d4065c63c412bd210a47fcb04a3403c58')]:
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('changed fixed model')
    ns={'__file__':str(root/'model.py')}
    exec(frozen,ns)
    torch=ns['torch']
    torch.set_num_threads(2)
    net=ns['load']()
    def decode(z,c):
        return net.generate_one(torch.tensor(z[None]).float(),torch.tensor(c[None]).float())[0][0].numpy().astype(float)
    f=ns['surface']()[-1]
    batch=48
    n=len(REGIMES)*batch
    observed=np.empty((n,4+24*260*3))
    truth=[]
    for idx in range(n):
        c,y,b,d=make(seed,*divmod(idx,batch),decode)
        observed[idx,:4]=c
        observed[idx,4:]=y.ravel()
        truth.append((c,b,d))
    with tempfile.TemporaryDirectory() as td:
        inp=Path(td)/'inputs.npy'
        np.save(inp,observed,allow_pickle=False)
        with tempfile.TemporaryFile() as output:
            subprocess.run([sys.executable,'-IB',str(here/'worker.py'),str(inp)],
                           cwd=root,stdout=output,check=True,timeout=560)
            output.seek(0,2)
            if output.tell()!=n*(7+24*260*3)*8:
                raise ValueError('bad response size')
            output.seek(0)
            out=np.fromfile(output,dtype='<f8').reshape(n,-1)
    if not np.isfinite(out).all() or abs(out[:,:7]).max()>2 or abs(out[:,7:]).max()>15:
        raise ValueError('nonfinite or outside output bounds')
    scores=[];safety=[]
    for (c,b,d),row in zip(truth,out):
        s,h=metrics(f,b,d,decode(row[:7],c),row[7:].reshape(d.shape))
        scores.append(s);safety.append(h)
    m=np.array(scores).reshape(len(REGIMES),batch,5).mean(1)
    h=np.min(safety,axis=0)
    pooled=m.mean(0)
    ok=bool((h>0).all() and (pooled<=POOL).all() and (m<=WORST).all())
    print(json.dumps(dict(pooled=pooled.tolist(),regimes=m.tolist(),minima=h.tolist(),
                          digest=hashlib.sha256(out.tobytes()).hexdigest())))
    return ok

if __name__=='__main__':
    try:
        result=evaluate(int(sys.argv[1]) if len(sys.argv)>1 else 12549)
    except Exception as ex:
        print(type(ex).__name__,str(ex)[:160])
        result=False
    print('seconds',round(time.monotonic()-start,3),'peak_bytes',Path('/sys/fs/cgroup/memory.peak').read_text().strip() if Path('/sys/fs/cgroup/memory.peak').exists() else 'unknown')
    print('reward',float(result))
    sys.exit(0 if result else 1)

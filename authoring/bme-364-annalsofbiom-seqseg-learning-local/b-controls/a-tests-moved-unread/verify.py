import hashlib
import sys
import json
import time
import subprocess
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from phantom import make, profiles

sys.path.insert(0, '/opt/acquisition')
from assembly import Segmentation

POOLED = np.array([.034,.0266,.0498,.0955,.049])
WORST = np.array([.0408,.0294,.0620,.108,.0666])


def collect(proc, meta, fields, rng):
    shape, h = meta['shape'],meta['half']
    side = 2*h+1
    edge = np.linspace(-1,1,side,dtype='f')**6
    edge = edge[:,None,None]+edge[None,:,None]+edge
    proc.stdin.write(json.dumps(meta).encode()+b'\n')
    proc.stdin.flush()
    crops, history = [], []
    while True:
        sizes = json.loads(proc.stdout.readline(256))
        if sizes == [len(crops),side,side,side] and crops:
            break
        assert len(crops)<meta['budget'] and len(sizes)==3
        assert all(type(x) is int and 0<=x<n for x,n in zip(sizes,shape[::-1]))
        c = np.array(sizes)
        if history:
            distances = np.abs(np.array(history)-c).max(1)
            assert 0<distances.min()<=h
        else:
            assert sizes==meta['seed']
        history.append(c)
        start = c[::-1]-h
        lo = np.maximum(0,start)
        hi = np.minimum(shape,start+side)
        g = tuple(map(slice,lo,hi))
        l = tuple(map(slice,lo-start,hi-start))
        crops.append((lo[::-1],l))
        data = np.zeros((2,side,side,side),'f')
        local = fields[(slice(None),)+g]
        distortion = edge[l]*(rng.normal(0,.045,(2,1,1,1)) +
                               .065*rng.standard_normal(local.shape,dtype='f'))
        data[(slice(None),)+l] = np.clip(.12+.76*local+distortion,0,1)
        proc.stdin.write(data.tobytes())
        proc.stdin.flush()
    result = np.frombuffer(proc.stdout.read(len(crops)*side**3*4),'<f4').reshape(len(crops),side,side,side)
    assert np.all((result>=0)&(result<=1))
    seg = Segmentation(shape)
    for (low,l),block in zip(crops,result):
        arr = block[l]
        seg.add_segmentation(arr,low,arr.shape[::-1])
    labels,n = nd.label(seg.assembly>=.5)
    root = labels[tuple(meta['seed'][::-1])]
    if not root:
        raise ValueError('seed lost')
    return labels==root, len(history)


def evaluate(p,t,thin,coords,spacing):
    fp = (p & ~t).sum()
    fn = (~p & t).sum()
    def surface(a):
        return np.argwhere(a & ~nd.binary_erosion(a))*spacing[::-1]
    x,y = surface(p),surface(t)
    dx,dy = cKDTree(y).query(x)[0], cKDTree(x).query(y)[0]
    # Local lumen volume in physical neighbourhoods.
    w = np.mgrid[-3:4,-3:4,-3:4].reshape(3,-1).T
    w = w[np.linalg.norm(w*spacing,axis=1)<=2.4+1e-8]
    idx = tuple((coords[:,None,:]+w+3).T[::-1])
    vol = lambda a: np.pad(a,3)[idx].sum(0)
    v = vol(t)
    err = abs(vol(p)-v)/np.maximum(v,1)
    return np.array([fn/t.sum(),fp/t.sum(),(thin&~p).sum()/thin.sum(),
                     (dx.sum()+dy.sum())/(len(x)+len(y)),err.mean()]), dx.max()


def main(seed, count):
    start = time.monotonic()
    digest = hashlib.sha256()
    proc = subprocess.Popen(['python3','-I','/opt/acquisition/runner.py'],
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd='/workspace')
    rows, normalized, coverage, extension = [], [], [], []
    try:
        for i in range(len(profiles)):
            metrics, spans, steps = [],[],[]
            for j in range(count):
                s = [seed,i,j]
                meta,fields,t,thin,c = make(i,s)
                p,n = collect(proc,meta,fields,np.random.default_rng(s+[9]))
                digest.update(p.tobytes())
                m,d = evaluate(p,t,thin,c,np.asarray(meta['spacing']))
                coverage.append(p[tuple(c.T[::-1])].mean())
                extension.append(d)
                metrics.append(m)
                spans.append(d)
                steps.append(n)
            rows.append(np.mean(metrics,0))
            scale = (meta['blur'][0]/.735)**1.5 * (meta['noise']/.105)
            normalized.append(rows[-1]/np.array([scale]*4+[1.]))
            print(i, np.round(rows[-1],6), 'max', round(max(spans),3), 'steps', steps,flush=True)
        proc.stdin.close()
        assert proc.wait(timeout=10)==0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    rows = np.array(rows)
    mean = rows.mean(0)
    normalized = np.asarray(normalized)
    print('mean',mean,'worst', normalized.max(0),'failed', (normalized>WORST).sum(0))
    print('mask digest',digest.hexdigest())
    print('minimum coverage',min(coverage),'maximum deviation',max(extension))
    print('regime failures',np.argwhere(normalized>WORST).tolist())
    print('elapsed',round(time.monotonic()-start,2),'peak',peak.read_text().strip() if (peak:=Path('/sys/fs/cgroup/memory.peak')).exists() else 'unavailable')
    return bool(np.all(mean<=POOLED) and np.all(normalized<=WORST) and min(coverage)>=.95 and max(extension)<=5.3)


if __name__=='__main__':
    ok = main(int(sys.argv[1]) if len(sys.argv)>1 else 378341, int(sys.argv[2]) if len(sys.argv)>2 else 8)
    print('reward',int(ok))
    sys.exit(0 if ok else 1)

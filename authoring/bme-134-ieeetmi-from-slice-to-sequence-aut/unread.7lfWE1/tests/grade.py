import hashlib
from pathlib import Path
import sys
import tempfile
import subprocess
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phantom import generate, REGIMES

SEED = 831509
COUNT = 8
POOL = np.array([.0432,.0385,.129,.183,.112])
STANDARD = np.array([.131,.131,.112,.278,.106])
ADVERSE = np.array([.131,.131,.192,.278,.177])
HARD = {1,3,5,8,9,10,11}
PREFIX = {'decoder.py': '991a4fcebfcecccd27cfbbd78d5b32b6b99e5d0043c14761930b83283987d841', 'evaluation_hook.py': 'ad91a6030c16f2dea983b33bfd2651561bf909a0730c14f164d056e1037fe20d', 'box_ops.py': '024139d767b6fedf88b4e90c1a1978fa9385c81160b0eb3dd9d597c99063b34d'}

def check_core():
    for name, digest in PREFIX.items():
        raw = Path('/workspace',name).read_bytes()
        if name != 'box_ops.py' and b'# === EDIT BELOW ===\n' not in raw:
            raise ValueError('missing boundary')
        if hashlib.sha256(raw if name == 'box_ops.py' else raw.split(b'# === EDIT BELOW ===\n')[0]).hexdigest() != digest:
            raise ValueError('changed inference core')


def area(box):
    n = box.shape[-1]//2
    return np.prod(np.maximum(box[...,n:]-box[...,:n],0),axis=-1)


def group(a):
    result = []
    for oid in np.unique(a[:,0]):
        rows = a[a[:,0]==oid,1:]
        if (np.diff(rows[:,0])!=1).any() or len(rows)<2:
            raise ValueError('invalid axial support')
        z0 = int(rows[0,0])
        z1 = int(rows[-1,0])+1
        boxes = rows[:,1:]
        bound = np.r_[boxes[:,:2].min(0),z0,boxes[:,2:].max(0),z1]
        result.append((bound,z0,z1,boxes))
    return result


def score(pred, truth, pitch):
    if (pred.dtype != np.float64 or pred.ndim!=2 or pred.shape[1]!=6 or len(pred)>864
        or not np.isfinite(pred).all() or (pred[:,:2]%1!=0).any() or (pred[:,0]<1).any()
        or (pred[:,1]<0).any() or (pred[:,1]>=18).any() or (pred[:,2:4]<0).any()
        or (pred[:,4:]>[144,120]).any() or (pred[:,4:]-pred[:,2:4]<=0).any()):
        raise ValueError('invalid output volume')
    for z in np.unique(pred[:,1]):
        b = pred[pred[:,1]==z,2:]
        lo = np.maximum(b[:,None,:2],b[None,:,:2])
        hi = np.minimum(b[:,None,2:],b[None,:,2:])
        ov = np.prod(np.maximum(hi-lo,0),axis=-1)
        if (np.triu(ov/(area(b)[:,None]+area(b)[None,:]-ov),1)>.85).any():
            raise ValueError('duplicate tissue')
    gt, pr = group(truth), group(pred)
    pairs = []
    for i,(a,*_) in enumerate(gt):
        for j,(b,*_) in enumerate(pr):
            inter = np.prod(np.maximum(0,np.minimum(a[3:],b[3:])-np.maximum(a[:3],b[:3])))
            iou = inter/(area(a)+area(b)-inter)
            if iou>.1:
                pairs.append((-iou,i,j))
    used, claimed = set(), set()
    cover = purity = center = size = step = common = edges = 0
    for _,i,j in sorted(pairs):
        if i in used or j in claimed:
            continue
        used.add(i)
        claimed.add(j)
        _,g0,g1,G = gt[i]
        _,p0,p1,P = pr[j]
        l,r = max(g0,p0),min(g1,p1)
        a,b = G[l-g0:r-g0],P[l-p0:r-p0]
        xy = np.maximum(a[:,:2],b[:,:2])
        uv = np.minimum(a[:,2:],b[:,2:])
        ov = np.prod(np.maximum(uv-xy,0),axis=1)
        cover += (ov/area(a)).sum()
        purity += (ov/area(b)).sum()
        err = (a-b)*pitch
        drift = (err[:,:2]+err[:,2:])*.5
        center += np.linalg.norm(drift,axis=1).sum()
        size += np.abs(err[:,:2]-err[:,2:]).sum()/2
        step += np.abs(np.diff(err,axis=0)).sum()/4
        common += r-l
        edges += r-l-1
    return np.array([len(truth)-cover,len(pred)-purity,center,size,step,
                     len(truth),len(pred),common,common,edges,
                     len(gt)-len(used),len(pr)-len(used),len(gt)])


def metrics(s):
    return np.divide(s[:5],s[5:10],out=np.full(5,np.inf),where=s[5:10]>0)


def evaluate():
    check_core()
    with tempfile.TemporaryDirectory() as directory:
        cases = []
        for r in range(len(REGIMES)):
            for k in range(COUNT):
                (vol,det,meta),truth = generate(SEED,r,k)
                np.savez(Path(directory,f'{len(cases)}.npz'),vol=vol,det=det,meta=meta)
                cases.append((truth,meta[0]))
        subprocess.run([sys.executable,'-IB','/tests/runner.py',directory,str(len(cases))],
                       check=True, timeout=480)
        scores = []
        trace = hashlib.sha256()
        for i,case in enumerate(cases):
            path = Path(directory,f'{i}.npy')
            if path.stat().st_size>50000:
                raise ValueError('oversize output')
            pred = np.load(path,allow_pickle=False)
            trace.update(pred.tobytes())
            scores.append(score(pred,*case))
    totals = np.asarray(scores).reshape(len(REGIMES),COUNT,-1).sum(axis=1)
    ok = True
    for r,s in enumerate([*totals,totals.sum(axis=0)]):
        pool = r==len(REGIMES)
        values = metrics(s)
        # Each area error has a separate ceiling conditional on the other.
        checks = values.copy()
        if not pool:
            checks[:2] = 0.25*values[:2] + (values[0]+values[1])
        failed = np.flatnonzero(checks>(POOL if pool else ADVERSE if r in HARD else STANDARD)).tolist()
        passed = not failed and s[10] <= .05*s[12] and s[11] <= .05*s[12]
        print('pool' if pool else f'r{r:02d}', *['%.7f'%v for v in values],
              *map(int,s[10:]), 'PASS' if passed else 'FAIL', failed)
        ok &= passed
    print('trace',trace.hexdigest())
    return ok

if __name__=='__main__':
    sys.exit(0 if evaluate() else 1)

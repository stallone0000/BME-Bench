import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import types
import numpy as np
import torch

ROOT = Path('/workspace/core')
HASHES = {'__init__': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'utils': '1002d5903355aefe79aaf2a1365ec8af0ad753967b0a2a83d57598a37539fd16', 'fim': '4df83119782ee339282c4941790f5cc7173ebfdc95edb90a336d2eed5c53fa2d', 'modules': 'e0889643e5d47074c977822740f8ef3daaed5ce4a5713f0119087e0879358960'}
SEED = 156481168027726
LIMIT = np.array([.0334, .0333, .0352, .01105, .00756])
CAP = np.array([.0355, .0360, .0380, .0150, .00988])

def load_frozen():
    # Only the checked calibration prefix is used by the numerical judge.
    for name, marker in [('__init__',None), ('utils',None), ('fim','def pack('),
                         ('modules','def compress(')]:
        data = (ROOT / (name+'.py')).read_bytes()
        if marker:
            data = data.split(marker.encode(), 1)[0]
        if hashlib.sha256(data).hexdigest() != HASHES[name]:
            raise ValueError('changed frozen source: '+name)
        if name == 'modules':
            model = types.ModuleType('frozen')
            exec(data, vars(model))
    return model


# median length, depth, scatter, substitutions, deletions, inserts,
# subfamily count, maximum spans, masked fraction scale, ambiguity
PROFILES = [
    (55, 160, .05, .05, .01, .01, 1, 2, .16, 0),
    (93, 100, .18, .26, .09, .08, 4, 4, .16, .01),
    (175, 52, .22, .10, .06, .02, 2, 5, .18, 0),
    (286, 33, .14, .35, .03, .04, 7, 1, .17, .03),
    (397, 24, .26, .20, .15, .12, 3, 5, .12, .04),
    (650, 15, .12, .08, .06, .08, 2, 4, .19, 0),
    (77, 120, .45, .18, .11, .02, 6, 3, .14, .05),
    (149, 68, .30, .03, .01, .15, 1, 5, .17, .02),
    (200, 50, .12, .42, .12, .01, 3, 2, .16, .07),
    (114, 80, .25, .15, .04, .08, 4, 5, .12, 0),
    (331, 29, .13, .05, .02, .03, 2, 3, .19, .01),
    (480, 22, .40, .30, .12, .09, 5, 5, .16, .02),
]

def family(seed, k, profile):
    length, depth, spread, sub, drop, ins, clades, patches, frac, amb = profile
    rng = np.random.default_rng([seed,k])
    alphabet = np.array(list("LAGVSERTIDPKQNFYMHWC"))
    def draw(n):
        return rng.choice(alphabet, n, p=np.array([10,9,7,7,7,7,6,6,6,5,5,5,4,4,4,3,2,2,1,1])/101)
    root = draw(length)
    if k in (5,9):
        root[:length//2] = np.resize(root[:13], length//2)
    if k==10:
        root[::2] = 'L'
    templates = [np.where(rng.random(length)<.28,draw(length),root) for _ in range(clades)]
    rows, spans = [], []
    for j in range(depth):
        idx = (j*clades//depth if k%2 else j%clades)
        p = sub*(.45 if (j//5)%2 else 1.35)
        arr = np.where(rng.random(length)<p,draw(length),templates[idx])
        arr[rng.random(length)<drop]='-'
        arr[rng.random(length)<amb]='X'
        insert = np.where(rng.random(length)<ins,np.char.lower(draw(length)),'')
        row = ''.join(np.char.add(arr,insert))
        size = int(np.clip(length*(1+rng.uniform(-spread,spread)),25,1000))
        row = (row + ''.join(draw(max(0,size-len(row)))))[:size]
        rows.append(row)
        n = len(row.replace('-',''))
        count = 0 if j%6==3 else int(rng.integers(1,patches+1))
        intervals = []
        if count:
            points = sorted(rng.choice(n,count,replace=False).tolist())
            if j%7==0:
                points[0] = 0
            if j%8==1:
                points[-1] = n-1
            for a,b in zip(points,points[1:]+[n]):
                w = rng.integers(1,max(1,int((b-a)*frac))+1)
                intervals.append([a,a+int(w)])
        spans.append(intervals)
    return rows, spans, int(rng.integers(2**31))


def reference(rows, spans):
    ids, pos, mask, ends = [], [], [], []
    for raw, spans_i in zip(rows, spans):
        seq = [4+'LAGVSERTIDPKQNFYMHWCXBUZO'.index(a) for a in raw.upper() if a!='-']
        ids.append(0)
        pos.append(0)
        cur = 0
        for i,(a,b) in enumerate(spans_i):
            ids.extend(seq[cur:a]+[33+i])
            pos.extend(range(cur+1,a+2))
            cur = b
        ids.extend(seq[cur:])
        pos.extend(range(cur+1,len(seq)+1))
        if spans_i:
            ids.append(2)
            pos.append(0)
        for i,(a,b) in enumerate(spans_i):
            mask.extend(range(len(ids),len(ids)+b-a))
            ids.extend([33+i]+seq[a:b])
            pos.extend([a+1]+list(range(a+1,b+1)))
        ends.append(len(ids)-1)
    return np.array(ids), np.array(pos), mask, ends


def decode(raw, n, lanes):
    data = np.frombuffer(raw,np.uint8).reshape(-1,19)
    q = np.empty((len(data),32),np.float64)
    q[:,::2] = data[:,:16]&15
    q[:,1::2] = data[:,:16]>>4
    q[q>=8] -= 16
    w = data[:,16:].astype(np.int64) @ np.array([1,256,65536])
    counts = w&7
    if np.any((counts>4) | (w>>(3+5*counts)!=0)):
        raise ValueError('refinement header')
    last = -1
    for j in range(4):
        ix = (w>>(3+5*j))&31
        use = counts>j
        if np.any(use & (ix<=last)):
            raise ValueError('refinement order')
        q[use,ix[use]] += .5
        last = ix
    q = q.reshape(-1,lanes,32).transpose(0,2,1).reshape(-1,lanes)
    if q[n:].any():
        raise ValueError('nonzero tail')
    return q[:n]


def measure(v, q, mask, ends):
    err = q-v[:,:,0]
    if not np.all((q >= np.floor(v[:,:,0])) & (q <= np.ceil(v[:,:,0]))):
        raise ValueError('local distortion')
    inject = err[:,:,None]*v[:,:,4:7]
    e = np.empty_like(inject)
    s = np.zeros_like(e[0])
    for i in range(len(e)):
        s = v[i,:,1:4]*s + inject[i]
        e[i] = s

    read = (e[mask]*v[mask,:,7:]).sum(2)
    return np.r_[(e**2).mean((0,1)), (read**2).mean(), (e[ends]**2).mean()], np.abs(e).max()


def main():
    model = load_frozen()
    cases = [family(SEED,k,row) for k,row in enumerate(PROFILES)]
    child = subprocess.run([sys.executable,'-I','-B',str(Path(__file__).with_name('runner.py'))],
                           input=json.dumps(cases).encode(), stdout=subprocess.PIPE, check=True)
    buf = memoryview(child.stdout)
    peaks = []
    print("archive", hashlib.sha256(buf).hexdigest())
    results = []
    for k,(rows,spans,key) in enumerate(cases):
        t,p,m,b = reference(rows,spans)
        n = len(t)
        size = ((n+31)//32)*model.LANES*19
        if buf[:8+16*n] != struct.pack('<II',n,n)+t.tobytes()+p.tobytes():
            raise ValueError('incorrect sequence or coordinates')
        buf = buf[8+16*n:]
        q = decode(buf[:size], n, model.LANES)
        buf = buf[size:]
        metrics, peak = measure(model.calibrate(t,p,key),q,m,b)
        peaks.append(peak)
        results.append(metrics)
        print(k,n,len(m),len(b),*metrics,peak,flush=True)
    if len(buf):
        raise ValueError('extra output')
    avg = np.mean(results,axis=0)
    print('mean',*avg)
    print('max',*np.max(results,axis=0))
    print("peak",max(peaks))
    return bool(max(peaks) <= 1.30 and np.all(avg<=LIMIT) and np.all(np.array(results)<=CAP))


if __name__ == '__main__':
    sys.exit(0 if main() else 1)

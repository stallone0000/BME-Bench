import hashlib
trace = hashlib.sha256()
from threadpoolctl import threadpool_limits
import time,sys,resource
import numpy as np
from phantoms import cine, profiles
from scipy.ndimage import uniform_filter

def require(ok,why):
    if not ok: raise ValueError(why)

def case(reg, seed):
    from agent import Scanner
    stream = cine(reg,seed)
    truth = next(stream)
    scan = Scanner(truth.copy(),12)
    old = np.zeros_like(truth)
    ans = []
    past = np.stack([old, truth],axis=-1)[None]
    for t,truth in enumerate(stream,1):
        lines = scan.state.selected_lines.copy()
        mask = scan.state.mask[..., -1].copy()
        m = np.where(mask, truth, 0.)
        output = scan.step(m.copy())
        p = scan.state.posterior_samples
        require(type(p) is np.ndarray and p.dtype==np.float64 and p.shape==(4,96,96,3)
                and np.isfinite(p).all() and p.min()>=0 and p.max()<=1,'particles')
        require(np.array_equal(output[mask],truth[mask]),'projection')
        require(np.array_equal(p[..., -1][:, mask],np.broadcast_to(m[mask],(4,mask.sum()))),'belief projection')
        require(np.all(p[...,:2]==past),'history')
        past = p[...,1:].copy()
        lo,hi = p[..., -1].min(0),p[..., -1].max(0)
        interval = hi-lo+10*np.maximum(0,np.maximum(lo-truth,truth-hi))
        nxt = scan.state.selected_lines.astype(int)
        require(np.min(abs(np.arange(96)[:,None]-nxt),axis=1).max()<=7,'coverage')
        trace.update(nxt.tobytes())
        trace.update(output.tobytes())
        trace.update(p[..., -1].tobytes())
        err = output-truth
        weight = np.sum(np.gradient(truth,axis=1)**2,axis=0)**2
        miss = np.min(abs(np.arange(96)[:,None]-lines.astype(int)),axis=1)>2
        ans.append([np.mean(err**2),np.mean(np.diff(err,axis=1)**2),np.mean((err-old)**2),
                    np.mean(uniform_filter(err,5,mode='nearest')**2),np.sqrt(weight[miss].sum()/weight.sum()) if weight.sum() else 0.,interval[~mask].mean()])
        old = err
    total = np.mean(ans,axis=0)
    total[4] = np.mean(np.array(ans)[1:,4])
    return total, lines

def root(x):
    y=x.copy()
    y[...,:4] **= .5
    return y

@threadpool_limits.wrap(limits=1)
def run(key, count=4, limit=12):
    start = time.monotonic()
    rows = []
    for r in range(limit):
        vals = [case(r,[key,r,i]) for i in range(count)]
        rows.append(np.mean([v[0] for v in vals],axis=0))
        print(r, *root(rows[-1]).round(7),flush=True)
    print('mean',*root(np.mean(rows,axis=0)).round(8))
    print('runtime',round(time.monotonic()-start,2),'rss_KiB',resource.getrusage(0).ru_maxrss)
    return root(np.array(rows)), root(np.mean(rows,axis=0))

if __name__=='__main__':
    run(*map(int,sys.argv[1:]))

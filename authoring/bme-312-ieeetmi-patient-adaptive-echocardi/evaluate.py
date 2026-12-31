import hashlib
import time,sys,resource
from threadpoolctl import threadpool_limits
import numpy as np
from phantoms import cine, profiles

trace = hashlib.sha256()
cols = np.arange(96)
dist = abs(cols[:,None]-cols)

def require(ok,why):
    if not ok: raise ValueError(why)

def best(w):
    # Four intervals, each seven wide. With nonnegative weights the union
    # can always be expanded to disjoint full intervals within the sector.
    gain = np.convolve(w, np.ones(7), 'valid')
    dp = np.zeros(97)
    for _ in range(4):
        dp[7:] = np.maximum.accumulate(gain+dp[:-7])
    return dp[-1]

def case(reg, seed):
    from agent import Scanner
    stream = cine(reg,seed)
    last = next(stream)[0]
    scan = Scanner(last.copy(),12)
    old = np.zeros_like(last)
    ans = []
    past = np.stack([old, last],axis=-1)[None]
    recent = []
    for t,(truth,fast) in enumerate(stream,1):
        batch = scan.state.selected_lines.astype(int)
        ref,raw = batch[:4],batch[4:]
        m = np.zeros_like(truth)
        m[:,ref],m[:,raw] = truth[:,ref],fast[:,raw]
        output = scan.step(m.copy())
        p = scan.state.posterior_samples
        require(type(p) is np.ndarray and p.dtype==np.float64 and p.shape==(4,96,96,3)
                and np.isfinite(p).all() and p.min()>=0 and p.max()<=1,'particles')
        require(np.array_equal(output[:,ref],truth[:,ref]),'projection')
        require(np.all(p[..., -1][:,:,ref]==truth[:,ref]),'belief projection')
        require(np.all(p[...,:2]==past),'history')
        past = p[...,1:].copy()
        lo,hi = p[..., -1].min(0),p[..., -1].max(0)
        interval = hi-lo+10*np.maximum(0,np.maximum(lo-truth,truth-hi))
        nxt = scan.state.selected_lines.astype(int)
        require(dist[nxt].min(0).max()<=7,'coverage')
        trace.update(nxt.tobytes())
        trace.update(output.tobytes())
        trace.update(p[..., -1].tobytes())
        err = output-truth
        w = np.sum(np.gradient(truth,axis=1)**2 + .35*(truth-last)**2,axis=0)
        opt = best(w)
        regret = max(0.,1-w[dist[ref].min(0)<=3].sum()/opt) if opt else 0.
        recent.append(dist[batch].min(0))
        age = np.min(recent[-3:],0)
        ans.append([np.mean(err**2),np.mean(err[:,raw]**2),np.mean((err-old)**2),
                    regret, np.mean(age**2),interval[:,~np.isin(cols,ref)].mean()])
        old,last = err,truth
    total = np.mean(ans,axis=0)
    total[3] = np.mean(np.array(ans)[1:,3])
    total[4] = np.mean(np.array(ans)[2:,4])
    return total

def root(x):
    y=x.copy()
    y[...,:4] **= .5
    return y

@threadpool_limits.wrap(limits=1)
def run(key, count=10, limit=8):
    start = time.monotonic()
    rows = []
    for r in range(limit):
        vals = [case(r,[key,r,i]) for i in range(count)]
        rows.append(np.mean(vals,axis=0))
        print(r, *root(rows[-1]).round(7),flush=True)
    print('mean',*root(np.mean(rows,axis=0)).round(8))
    print('runtime',round(time.monotonic()-start,2),'rss_KiB',resource.getrusage(0).ru_maxrss)
    return root(np.array(rows)), root(np.mean(rows,axis=0))

if __name__=='__main__':
    run(*map(int,sys.argv[1:]))

"""Interface-only edge, isolation, FIFO, and prefix tests."""
import hashlib
import numpy as np
from phantoms import cine
from evaluate import require,dist

def exercise(iterator):
    from agent import Scanner
    arr = iter(iterator)
    cal = next(arr)[0]
    scan = Scanner(cal.copy(),12)
    old = np.stack([np.zeros_like(cal),cal],axis=-1)[None]
    recorded = []
    def readonly(callback):
        def checked(*args,**kwargs):
            inputs = [a for a in args if isinstance(a,np.ndarray)]
            saved = [a.copy() for a in inputs]
            out = callback(*args,**kwargs)
            require(all(np.array_equal(x,y) for x,y in zip(saved,inputs)),'mutated arguments')
            return out
        return checked
    scan.selector.sample = readonly(scan.selector.sample)
    scan.perception.posterior_sample = readonly(scan.perception.posterior_sample)
    for truth,fast in arr:
        batch = scan.state.selected_lines.copy()
        h,f = batch[:4],batch[4:]
        m = np.zeros_like(cal)
        m[:,h] = truth[:,h]
        m[:,f] = fast[:,f]
        out = scan.step(m)
        p = scan.state.posterior_samples
        require(p.shape==(4,96,96,3) and p.dtype==np.float64 and
                np.all((p>=0)&(p<=1)) and np.all(p[...,:2]==old),'edge history')
        old = p[...,1:].copy()
        require(np.all(p[...,2][:,:,h]==m[:,h]),'edge projection')
        mean = p[...,2].mean(0)
        mean[:,h] = m[:,h]
        require(np.array_equal(out,mean),'mean')
        nxt = scan.state.selected_lines
        require(dist[nxt].min(0).max()<=7,'edge coverage')
        recorded.append(hashlib.sha256(p.tobytes()+nxt.tobytes()+out.tobytes()).digest())
    require(len(recorded)==18,'complete cine')
    return recorded

def check(key):
    for value in (0.,1.):
        a = np.full((96,96),value)
        exercise([(a,a)]*19)
    seq = list(cine(6,[key,6,117]))
    a = exercise(seq)
    b = exercise(seq[:10]+[(1-x,1-y) for x,y in seq[10:]])
    require(a[:9]==b[:9],'prefix')
    require(a==exercise(seq),'replay')
    step = np.tile(np.arange(96)>=48,(96,1)).astype(float)
    exercise([(step,step)]*19)

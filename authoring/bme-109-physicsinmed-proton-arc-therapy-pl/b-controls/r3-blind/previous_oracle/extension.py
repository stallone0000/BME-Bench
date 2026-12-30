# Extension point
import ctypes
import numpy as np
from functools import lru_cache


def plan(case):
    c = case
    m = c['machine']
    W = c['windows']
    V = c['levels']
    speeds = linspace(0,m['v_max'],V)
    duration = .005*c['mu']+.002*(c['spots']-1)
    empty = np.full((V,V),np.inf)
    @lru_cache(None)
    def transfer(left,right,gap,switch):
        a = empty.copy()
        for u,v0 in enumerate(speeds):
            if v0*left > c['window']:
                break
            for v,v1 in enumerate(speeds):
                if v1*right>c['window']:
                    break
                if abs(v0*v0-v1*v1)>2*m['a_max']*gap:
                    continue
                a[u,v] = calc_time_between_segments([left,right],[switch],[gap],
                                                       c['window'],1,v0,v1,m)
        return a
    # Only build transfers that appear in the aperture catalogue.
    pairs = set()
    records = []
    for s,slot in enumerate(W):
        records.append(len(slot))
        for a,r in slot:
            records.extend((a,len(r),*r))
            pairs.update((b,b+1,c['down']) for b in range(a,a+len(r)-1))
            if s:
                pairs.update((b+len(t)-1,a,c['up']) for b,t in W[s-1])
    idx = np.full((len(duration),)*2,-1,np.int32)
    matrices = []
    for a,b,sw in sorted(pairs):
        idx[a,b]=len(matrices)
        matrices.append(transfer(float(duration[a]),float(duration[b]),(b-a)*c['pitch'],sw))
    nt,_,na,nv = c['wet'].shape
    pars = np.array([len(W),V,na,nv,nt,c['band'],c['period'],c['phase0'],
                     c['goal'],c['floor'],(len(W)-1)*c['up']+
                     len(W)*(7*duration.min()+6*c['down']),*c['limits']],np.float64)
    out = np.zeros(1+len(W)+2*na,np.int32)
    args = [pars,np.array(records,np.int32),duration,idx,np.array(matrices),
            np.ascontiguousarray(c['wet'].transpose(1,2,0,3)),
            np.ascontiguousarray(c['obstruction']),out]
    fn = ctypes.CDLL('/workspace/search.so').solve
    fn.argtypes = [ctypes.c_void_p]*len(args)
    fn.restype = None
    fn(*(x.ctypes.data for x in args))
    n = int(out[0])
    j = len(W)+1
    return dict(choice=out[1:j].tolist(),trim=out[j:j+n].tolist(),
                speed=out[j+n:j+2*n].tolist())

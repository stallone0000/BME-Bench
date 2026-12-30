import ctypes as ct
import numpy as np
from pathlib import Path
_lib = ct.CDLL(str(Path(__file__).with_name('phase.so')))
_lib.infer.restype = ct.c_int
_lib.infer.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int,
                       ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]


def estimate(case, pairs):
    n = len(case['sites'])
    raw = []
    for bad, calls in case['fragments']:
        raw.extend((bad,len(calls)))
        for call in calls:
            raw.extend(call)
    first = {}
    links = []
    for i,site in enumerate(case['sites']):
        if site['phase']:
            key, side = site['phase']
            j, prev = first.setdefault(key,(i,side))
            if i!=j:
                links.append((i,j,prev^side))
    f = np.asarray(raw,dtype='d')
    l = np.asarray(links,dtype='i')
    p = np.asarray(pairs,dtype='i')
    table = np.asarray(emissions(case, log_space=True),dtype='d')
    out = np.zeros(n+2*len(pairs))
    ok = _lib.infer(n,len(p),p.ctypes.data,table.ctypes.data,len(case['fragments']),
               f.ctypes.data,len(l),l.ctypes.data,out.ctypes.data)
    if not ok:
        raise ValueError("No compatible family state for the supplied evidence")
    np.clip(out,0.,1.,out=out)
    scores = out[n:].reshape(-1,2)
    if not case['affected']:
        scores[:,1] = scores[:,0]-scores[:,1]
    scores[:,1] = np.clip(scores[:,1],0,scores[:,0])
    return out[:n].tolist(), scores.tolist()

import ctypes as ct
from pathlib import Path
_lib = ct.CDLL(str(Path(__file__).with_name('phase.so')))
_lib.infer.restype = ct.c_int
_lib.infer.argtypes = [ct.c_int, ct.c_int, ct.POINTER(ct.c_int),
                       ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)]


def estimate(case, pairs):
    data = []
    groups = {}
    for i, s in enumerate(case['sites']):
        data.extend((' MF'.index(s['confirmed'] or ' '), s['dn'], s['bias'], s['error']))
        for counts in s['reads']:
            data.extend(counts)
        if s['phase']:
            group, side = s['phase']
            groups.setdefault(group, []).append((i, side, 0, 0))
    molecules = list(case['molecules'])
    for junk, calls in case['fragments']:
        molecules.append(('P', junk, [(i,b,f,0) for i,b,f in calls]))
    molecules.extend(('P', 0, calls) for calls in groups.values())
    data.append(len(molecules))
    for kind, junk, calls in molecules:
        data.extend(('PMFS'.index(kind), junk, len(calls)))
        for c in calls:
            data.extend(c)
    n, m = len(case['sites']), len(pairs)
    out = (ct.c_double * (n+2*m))()
    endpoints = (ct.c_int * (2*m))(*(x for pair in pairs for x in pair))
    if not _lib.infer(n, m, endpoints, (ct.c_double * len(data))(*data), out):
        raise ValueError('incompatible observations')
    def prob(v):
        return min(1., max(0., v))
    scores = []
    for i in range(n, n+2*m, 2):
        p, both = out[i:i+2]
        scores.append([prob(p), prob(min(p, both if case['affected'] else p-both))])
    return list(map(prob, out[:n])), scores

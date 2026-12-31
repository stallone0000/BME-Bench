"""Construct separate nonnegative block error vectors violating each cap alone."""
from itertools import combinations
from pathlib import Path
import json
from summary import limit, a, t
scope={}
code=(t/'tests/verify_bme216.py').read_text()
exec(code[code.index('EXPECTED_SENSOR_SHA256 ='):code.index('@dataclass')],scope)
labels=['Pooled',*scope['EXPOSURES']]
groups=[range(1,6),*scope['EXPOSURES'].values()]
weight=[[int(i in g)/len(g) for i in range(1,6)] for g in groups]
def solve(m):
    mat=[r[:] for r in m]
    for i in range(5):
        pick=max(range(i,5),key=lambda j: abs(mat[j][i]))
        if abs(mat[pick][i])<1e-10: return
        mat[i],mat[pick]=mat[pick],mat[i]
        mat[i]=[x/mat[i][i] for x in mat[i]]
        for j in range(5):
            if j!=i:
                mat[j]=[x-mat[j][i]*y for x,y in zip(mat[j],mat[i])]
    return [r[-1] for r in mat]
def dot(r,x): return sum(a*b for a,b in zip(r,x))
proof={}
for j,axis in enumerate('ABCDEF'):
    rows=[w+[lim[j]] for w,lim in zip(weight,limit)]
    rows+=[[-float(i==k) for k in range(5)]+[0] for i in range(5)]
    for i,label in enumerate(labels):
        others=rows[:i]+rows[i+1:]
        for basis in combinations(others,5):
            x=solve(basis)
            if x is None or any(dot(r,x)>r[-1]+1e-10 for r in others): continue
            x=[max(0,z*.9999) for z in x]
            if dot(rows[i],x)>rows[i][-1]:
                proof[label+' '+axis]=x
                break
        else:raise AssertionError((label,axis))
(a/'r1/final/independent_locks.json').write_text(json.dumps(proof,indent=2))
print(len(proof),'nonredundant inequalities on block means')

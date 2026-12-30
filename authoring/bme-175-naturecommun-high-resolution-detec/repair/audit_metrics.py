"""Check score_panel using disjoint integer sets and direct differences."""
import itertools
import sys
sys.path[:0] = ['/workspace','/tests']
import numpy as np
from postprocessing import merge_adjacent_bins, STATES
from scoring import validate_runs_and_decode, score_panel, aggregate_metrics, STATES as S
assert np.array_equal(STATES, S)

def events(labels):
    for c, row in enumerate(labels):
        i = 0
        for j, chunk in itertools.groupby(row):
            k = i + len(list(chunk))
            if j != 1:
                yield c, i, k-1, *STATES[j]
            i=k

def check(y, pred):
    truth = [(*e, bool(i%2)) for i,e in enumerate(events(y))]
    calls = list(events(pred))
    matches = []
    for c,l,r,x,z,_ in truth:
        u = set(range(l,r+1))
        matches.append(any(5*len(u & v) >= 3*len(u | v)
            for d,a,b,g,h in calls if (d,g,h)==(c,x,z) for v in [set(range(a,b+1))]))
    decoded,ev = validate_runs_and_decode(merge_adjacent_bins(pred),*pred.shape)
    assert np.array_equal(decoded,pred) and ev==calls
    counts=score_panel(decoded,ev,y,truth)
    miss = [[hits.count(False),len(hits)] for hits in (matches[::2],matches[1::2])]
    def edges(a):
        return {(i,j) for i,r in enumerate(a) for j in range(1,len(r)) if r[j]!=r[j-1]}
    true_bp, pred_bp=edges(y),edges(pred)
    expected=miss+[[len(calls)-sum(matches),len(calls)],
                   [(pred[y!=1]!=y[y!=1]).sum(),(y!=1).sum()],
                   [len(true_bp^pred_bp),len(true_bp)+len(pred_bp)]]
    assert list(counts.values())==expected

for x,y,k in itertools.product(range(7),range(7),[0,1,2]):
    a=np.ones((2,10),int)
    b=a.copy()
    a[0,x:x+4],b[0,y:y+4]=3,3
    a[1,:5],b[1,:3]=0,k
    check(a,b)
rng=np.random.default_rng(401)
def panel():
    rows=np.ones((8,60),int)
    for row in rows:
        i=0
        while i<=57:
            end=min(60,i+rng.integers(3,12))
            row[i:end]=rng.choice([0,2,3,4,5,6])
            i=end+rng.integers(1,5)
    return rows
for i in range(100):
    a=panel()
    check(a,panel())
    check(a,a)
    check(a,np.ones_like(a))
for invalid in [[1,0,0,1],[0,0,0,3,3,3]]:
    row=np.array([invalid])
    try:
        validate_runs_and_decode(merge_adjacent_bins(row),*row.shape)
    except ValueError: pass
    else: raise AssertionError('invalid calls accepted')
print('447 metric comparisons and two structural negatives passed')

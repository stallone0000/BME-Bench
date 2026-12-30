import itertools, numpy as np
from metrics import score
from postprocessing import merge_adjacent_bins, STATES
from phantom import PAIRS, sample, PANELS
assert (PAIRS == STATES).all()
rng = np.random.default_rng(856)
def intervals(a):
    out=[]
    for c,row in enumerate(a):
        k = 0
        for label,g in itertools.groupby(row):
            stop = k+len(list(g))
            if label!=1:
                out.append((c,label,set(range(k,stop))))
            k=stop
    return out
def check(a,b,mask):
    true, pred=intervals(a),intervals(b)
    expected = np.zeros((5,2),int)
    for c,t,u in true:
        hit=any(c==i and t==j and 5*len(u&v)>=3*len(u|v) for i,j,v in pred)
        expected[int(mask[c,min(u)])]+=[int(not hit),1]
        expected[2,0]-=int(hit)
    expected[2]+=len(pred)
    for c,j in np.ndindex(a.shape):
        if a[c,j]!=1:
            expected[3]+=[int(a[c,j]!=b[c,j]),1]
        if j:
            ea=a[c,j]!=a[c,j-1]
            eb=b[c,j]!=b[c,j-1]
            expected[4]+=[int(ea!=eb),int(ea)+int(eb)]
    got=score(a,mask,merge_adjacent_bins(b))
    assert np.array_equal(got,expected),(got,expected)
for p in PANELS:
    data,a,s=sample(7780,p,n=16,m=80)
    check(a,a,s)
    check(a,np.ones_like(a),s)
    for k in range(15):
        _,b,_=sample(459+k,p,n=16,m=80)
        check(a,b,s)
for x in range(7):
    for y in range(7):
        for z in (0,1):
            a=np.ones((2,10),int)
            b=a.copy()
            a[0,x:x+4]=3
            a[1,0:5]=0
            b[0,y:y+4]=3
            b[1,:3]=z
            check(a,b,a==3)
for invalid in [[1,0,0,1],[0,0,0,3,3,3]]:
    row=np.array([invalid])
    try:
        score(row,row==0,merge_adjacent_bins(row))
    except ValueError: pass
    else: raise AssertionError('invalid calls accepted')
print('302 metric comparisons and 2 structural negatives passed')

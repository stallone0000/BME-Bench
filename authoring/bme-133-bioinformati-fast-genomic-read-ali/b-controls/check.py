import sys
from pathlib import Path
base = Path(__file__).resolve().parent
tests = base.parents[2]/'tasks'/base.parent.name/'tests'
sys.path.insert(0,str(tests))
from panels import names, generate, rc
for i,name in enumerate(names):
    it=iter(generate(i))
    twins=both=one=0
    for p in range(40):
        f,n,L,*vals=next(it).split()
        L=int(L)
        mean,sd,*rest=map(float,vals)
        seen=set()
        for j in range(int(f)):
            w,s=next(it).split()
            assert 2*L<=len(s)<=1000 and abs(len(s)-mean)<=5*sd
            seen.add(min(s[:L]+s[-L:],rc(s[:L]+s[-L:])))
        twins+=len(seen)<int(f)
        for j in range(int(n)):
            x,q,y,t=next(it).split()
            assert len(x)==len(q) and len(y)==len(t)
            assert all(3<=ord(c)-33<=42 for c in q+t)
            d,e=abs(len(x)-L),abs(len(y)-L)
            assert max(d,e)<=8
            both+=min(d,e)>0
            one+=d==e==1
    assert next(it,None)==None and 8<=twins<=28 and both==600 and one==504
    print(name,twins,both,one)

from pathlib import Path
import json,math,collections,itertools
b=Path(__file__).resolve().parent
settings=[]
for i in range(12):
    d=json.loads((b/'supplied'/f'{i}.json').read_text())
    for j,(a,o,t,w) in enumerate(zip(d['cal'],d['optical'],d['target'],[3]*4+[.62]*2+[.8]*2+[.335]*2)):
        assert math.isclose(abs(a-o)/w,.065 if j<6 else .024)
        assert math.isclose(abs(t-o)/w,(.014 if j<6 else .0035)*(.8+i%6*.085))
    T=len(d['phase'])
    inp=list(map(float,d['fit'].split()))[3102+44*T:]
    r=round((inp[0]/.00027-.8)/.12)
    settings.append(r)
    for a,k in zip(inp,([.00027]*3+[.00096]*3)*2+[.00017]*72):
        assert math.isclose(a,k*(.8+.12*r))
    rows=[inp[84*t:84*t+84] for t in range(1,T+1)]
    delay=sum((x[0]==-999)-(x[6]==-999) for x in rows[:2])
    present=[]
    for j,lag in [(0,delay),(6,-delay)]:
        gap=[]
        seen=set()
        for k,row in enumerate(rows):
            assert row[j:j+6].count(-999) in (0,6)
            if not 0<=k-lag<T: assert row[j]==-999
            elif row[j]==-999: gap.append(k)
            else: seen.add(k-lag)
        assert 3<=len(gap)<=7 and 4<=gap[0]<=T-10 and gap[-1]==gap[0]+len(gap)-1
        present.append(seen)
    assert len(set.union(*present))==T and len(set.intersection(*present))>=2*(9+r)
    n=int(d['replay'].split()[2])
    y=d['truth'][2+84*n:2+87*n]
    a=y[2::3]
    assert all(x<=z for x,z in zip([0]+a,a))
    slack=sum(min(y[k:k+2])==0 for k in range(0,len(y),3))
    print(i,T,r,delay,n,slack,sum(x<z for x,z in zip([0]+a,a)),a[-1],*d['truth'][:2])
assert sorted(settings)==sorted(list(range(4))*3)

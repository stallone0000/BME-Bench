import json,math,collections,pathlib
root=pathlib.Path('../../../../tasks/bme-124-iros-cressim-mpm-a-material-point/tests')
for i in range(12):
 d=json.loads((root/f'{i}.json').read_text())
 for label in ('fit','replay'):
    a=iter(map(float,d[label].split()))
    def take(n):return [next(a) for _ in range(n)]
    n,m,t,h,dt,tau=take(6)
    assert n==512 and m==24 and 36<=t<=80 and 1<=h<=1.6 and .04<=dt<=.08 and .2<=tau<=1.5
    reg=[take(6)[5] for _ in range(512)]
    markers=take(24)
    assert len(set(markers))==24 and sorted(collections.Counter(reg[int(j)] for j in markers).values())==[6]*4
    for k in range(int(t)):
        for b in range(2):
            v=take(13)
            assert 5<=v[3]<=60 and all(5<=x<=1000 for x in v[4:7])
            assert math.hypot(*v[7:10])<1.05 and math.hypot(*v[10:])<.3
        take(18)
    if label=='fit':
        T=int(t)
        assert T==len(d['phase'])==48+4*(i//4)
        assert all(.02<=p<=.48 for p in d['phase'])
        sigma=take(84)
        assert abs(sigma[0]-.0009*(.8+.12*(i%4)))<1e-12
        rows=[take(84) for _ in range(T)]
        for k,row in enumerate(rows):
            assert row[12:].count(-999)==3*(15+(k+i)%5)
        delay=i%5-2
        seen=[]
        for j,s in enumerate((delay,-delay)):
            lost=[k for k in range(T) if 0<=k-s<T and rows[k][6*j]==-999]
            assert 3<=len(lost)<=7 and 4<=lost[0]<=T-10 and lost[-1]-lost[0]+1==len(lost)
            seen.append({k-s for k in range(T) if rows[k][6*j]!=-999})
        assert seen[0]|seen[1]==set(range(T))
    assert not list(a)
 print(i,T,int(t),tau,delay,d['truth'][:2])

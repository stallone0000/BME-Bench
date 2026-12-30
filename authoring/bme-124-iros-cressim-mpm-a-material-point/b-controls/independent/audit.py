import json,math,collections
counts=collections.Counter()
for i in range(12):
    d=json.load(open('generated/%s.json'%i))
    for field in ('fit','replay'):
        x=list(map(float,d[field].split()))
        n,m,T=map(int,x[:3])
        h,dt,tau=x[3:6]
        assert 400<=n<=900 and m==24 and 36<=T<=80 and 1<=h<=1.6 and .04<=dt<=.08 and .2<=tau<=1.5
        markers=list(map(int,x[6+n*6:6+n*6+m]))
        assert len(set(markers))==24
        if field=='fit':assert collections.Counter(x[6+6*k+5] for k in markers)=={k:6 for k in range(4)}
        s=6+6*n+m
        for k in range(T):
            for j in (0,13):
                z=s+44*k+j
                assert 5<=x[z+3]<=60 and all(5<=a<=1000 for a in x[z+4:z+7])
                assert math.hypot(*x[z+7:z+10])<1 and math.hypot(*x[z+10:z+13])<.3
        if field=='replay':
            assert len(x)==s+44*T
            continue
        offset=s+44*T
        sigma=x[offset:offset+84]
        r=round((sigma[0]/.009-.8)/.12)
        assert all(abs(v-(.8+.12*r)*w)<1e-7 for v,w in zip(sigma,([.009]*3+[.032]*3)*2+[.00085]*72))
        counts[r,T]+=1
        loss=[]
        for k in range(T):
            row=x[offset+84*(k+1):offset+84*(k+2)]
            assert len(row)==84 and all(row[j:j+3].count(-999) in (0,3) for j in range(0,84,3))
            loss.append(row[12:].count(-999)//3)
        assert all(a==4+(loss[0]-4+k)%6 for k,a in enumerate(loss))
print(counts)

import json,math,sys
from pathlib import Path
from collections import Counter
for folder in sys.argv[1:]:
    coverage=Counter()
    for i in range(12):
        d=json.loads((Path(folder)/f'{i}.json').read_text())
        for key in ['fit','replay']:
            a=list(map(float,d[key].split()))
            n,m,T=map(int,a[:3])
            h,dt,tau=a[3:6]
            assert 400<=n<=900 and m==24 and 36<=T<=80 and 1<=h<=1.6 and .04<=dt<=.08 and .2<=tau<=1.5
            region=a[11:6+n*6:6]
            offset=6+6*n
            marked=list(map(int,a[offset:offset+m]))
            assert len(set(marked))==m
            offset+=m
            for k in range(T):
                for j in range(2):
                    start=offset+44*k+13*j
                    b=a[start:start+13]
                    assert 5<=b[3]<=60 and min(b[4:7])>=5 and max(b[4:7])<=1000
                    assert math.hypot(*b[7:10])<1.05 and math.hypot(*b[10:])<.3
            offset+=44*T
            C=12+3*m
            if key=='replay':
                assert len(a)==offset
                for tag in ['truth','mid']:
                    x=d[tag]
                    assert len(x)==2+C*T+12*n and .65<=x[0]<=1<=x[1]<=1.45 and all(map(math.isfinite,x))
                continue
            assert Counter(region[k] for k in marked)=={k:6 for k in range(4)}
            assert T==48+4*(i%3)
            coverage[T]+=1
            s=(.8+.12*(i%4))/5
            assert all(abs(x-s*y)<1e-10 for x,y in zip(a[offset:offset+C],([.0045]*3+[.016]*3)*2+[.0017]*72))
            offset+=C
            assert len(a)==offset+C*T
            gaps=[[],[]]
            for k in range(T):
                row=a[offset+C*k:offset+C*(k+1)]
                for j in range(2):
                    missing=row[6*j:6*j+6].count(-999)
                    assert missing in [0,6]
                    if missing:gaps[j].append(k)
                assert row[12:].count(-999)==3*(15+(i+k)%5)
                assert all(row[j:j+3].count(-999) in [0,3] for j in range(12,C,3))
            for j in range(2):
                lag=[(i*3)%5-2,2-(i*3)%5][j]
                assert all(k in gaps[j] for k in range(T) if not 0<=k-lag<T)
                gap=[k for k in gaps[j] if 0<=k-lag<T]
                assert 3<=len(gap)<=7 and 4<=gap[0]<=T-10 and gap==list(range(gap[0],gap[0]+len(gap)))
    print(folder,coverage,'passed')

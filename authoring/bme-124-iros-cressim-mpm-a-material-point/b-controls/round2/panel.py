from pathlib import Path
import math,json,subprocess,sys,itertools
root=Path(__file__).resolve().parent
for i in range(12):
    name=str(i)+'.json'
    d=json.loads((root/'supplied'/name).read_text())
    T=len(d['phase'])
    assert all(3<=len(list(g))<=8 for _,g in itertools.groupby(d['bank']))
    assert all(.02<=x<=.48 for x in d['phase'])
    for kind in ['fit','replay']:
        x=list(map(float,d[kind].split()))
        n=int(x[2])
        assert x[:2]==[512,24] and 36<=n<=80 and 1<=x[3]<=1.6 and .04<=x[4]<=.08 and .2<=x[5]<=1.5
        m=list(map(int,x[3078:3102]))
        assert len(set(m))==24 and sorted(x[11+j*6] for j in m)==sorted(list(range(4))*6)
        for k in range(n):
            for j in (0,13):
                a=3102+44*k+j
                assert 5<=x[a+3]<=60 and all(5<=v<=1000 for v in x[a+4:a+7])
                assert math.hypot(*x[a+7:a+10])<1.05 and math.hypot(*x[a+10:a+13])<.3
        if kind=='fit':
            y=x[3102+44*n:]
            assert len(y)==84*(T+1)
            rows=[y[k:k+84] for k in range(84,len(y),84)]
            missing=[r[12:].count(-999)//3 for r in rows]
            assert missing==[15+(missing[0]-15+k)%5 for k in range(T)]
            assert all(-.0025<=v<.0025 or v==-999 for r in rows for v in r[12:])
    diff=[]
    for key,p in [('mid',[2.5]*4+[.41]*2+[1.58]*2+[.1925]*2),('truth',d['target'])]:
        inp=d['replay']+' '+' '.join(map(str,p))+'\n'
        result=list(map(float,subprocess.check_output([root/'reference/bench'],input=inp.encode()).split()))
        assert len(result)==len(d[key])==2+87*n+6144
        diff.append(max(abs(a-b) for a,b in zip(result,d[key])))
        assert diff[-1]<.0003 and .65<=result[0]<=result[1]<=1.45
        d[key]=result
    print(i,T,n,diff,flush=True)
    for key in ('cal','optical'): del d[key]
    (Path(sys.argv[1])/name).write_text(json.dumps(d,separators=(',',':'))+'\n')

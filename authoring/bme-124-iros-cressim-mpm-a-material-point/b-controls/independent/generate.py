import json, math, subprocess
for i in range(12):
    src=json.load(open(f'original/{i}.json'))
    x=src['replay'].split()
    n,m,T=map(int,x[:3])
    start=6+6*n+m
    assert len(x)==start+44*T
    mode=i%6
    for k in range(T):
        for j in range(2):
            base=start+44*k+13*j+7
            for l in range(6):
                a=base+l
                phase=(k+1)/T
                gain=[1+.13*math.sin(21*phase+j*math.pi), 1-.26*(k%13<3),
                      1+.12*(1 if l>=3 else -1), 1-.35*(j==1 and .4<phase<.65),
                      1+.14*math.cos(phase*phase*29+l),1-.28*(j==0 and k%9<4)][mode]
                x[a]=str(float(x[a])*gain)
            for off,bound in ((0,1),(3,.3)):
                assert math.hypot(*map(float,x[base+off:base+off+3]))<bound
    def run(p):
        out=list(map(float,subprocess.check_output(['ref/bench'],input=(' '.join(x)+' '+' '.join(map(str,p))).encode()).split()))
        print(i,out[:2],flush=True)
        assert len(out)==2+84*T+n*12 and .65<=out[0]<=out[1]<=1.45
        return out
    json.dump(dict(fit=src['fit'],p=src['p'],replay=' '.join(x)+'\n',target=run(src['p']),nominal=run([2.5]*4+[.41]*2+[1.58]*2+[.1925]*2)),open(f'generated/{i}.json','w'),allow_nan=False)
